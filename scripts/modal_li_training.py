"""One pinned Li training/evaluation pair per H100 job; separate CPU-only preflight.

modal run --detach scripts/modal_li_training.py::cpu_app
modal run --detach scripts/modal_li_training.py::app --method is --seed 0
"""

import csv
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from uuid import uuid4


VOLUME_NAME = 'li-replication'
REMOTE_UPSTREAM = Path('/opt/li')
REMOTE_REPO = Path('/opt/offpolicy-maxrl')
VOLUME_ROOT = Path('/li-runs')
EXPECTED_WORKSPACE = 'changxig'
CONFIG = 'configs/replication/li_frozen.json'
WRAPPER = 'scripts/li_replication.py'
DRIVER = 'scripts/li_evaluation_process.py'
AGREEMENT_BAND_PP = 5.5
CPU_CORES = 8
MEMORY_MIB = 32768
TIMEOUT_SECONDS = 7200


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds').replace('+00:00', 'Z')


def write_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')
        temporary = stream.name
    Path(temporary).replace(path)


def validate_request(method, seed, hourly_usd):
    if method not in ('is', 'is_sc') or type(seed) is not int or seed not in (0, 1, 2):
        raise ValueError('method must be is or is_sc, and seed must be 0, 1, or 2')
    if (type(hourly_usd) not in (int, float) or
            not math.isfinite(hourly_usd) or hourly_usd < 0):
        raise ValueError('hourly_usd must be a finite nonnegative machine rate')


def logged_command(argv, cwd, env, emit, heartbeat, deadline):
    """Stream one owned process group; snapshot even during quiet compilation."""
    argv = list(map(str, argv))
    emit('$ ' + shlex.join(argv))
    process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, errors='replace',
                               bufsize=1, start_new_session=True)
    output = queue.Queue()

    def read_output():
        with process.stdout:
            for line in process.stdout:
                output.put(line.rstrip('\n'))
        output.put(None)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    lines = []
    try:
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError('worker command exceeded its deadline')
            heartbeat()
            try:
                line = output.get(timeout=1)
            except queue.Empty:
                continue
            if line is None:
                break
            emit(line)
            lines.append(line)
        returncode = process.wait(timeout=max(1, deadline - time.monotonic()))
        if returncode:
            raise RuntimeError(f'command exited {returncode}: {shlex.join(argv)}; '
                               + '\n'.join(lines[-12:]))
        return '\n'.join(lines)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        reader.join(timeout=2)


def validate_evaluation(path, method, seed, spec):
    result = json.loads(Path(path).read_text())
    if (result['method'], result['training_seed'], result['upstream_commit'],
            result['model_revision']) != (method, seed, spec['upstream_commit'], spec['revision']):
        raise ValueError('evaluation provenance differs from the pinned protocol')
    if result['n_completions'] != 512 or result['n_prompts'] != 64:
        raise ValueError('evaluation must contain 64 puzzles and 512 responses')
    if result['evaluation_settings'] != {'n_prompts': 64, 'n_samples': 8, 'seed': 0}:
        raise ValueError('evaluation settings differ from the pinned held-out protocol')
    accuracy = result['mean_accuracy']
    if type(accuracy) not in (int, float) or not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError('invalid evaluation accuracy')
    if result['published_fraction'] != spec['reported_accuracy'][method]:
        raise ValueError('published reference differs from the pinned protocol')
    return result


def checkpoint_manifest(directory):
    directory = Path(directory)
    hf = directory / 'actor/huggingface'
    if not (hf / 'config.json').is_file() or not any(
            p.stat().st_size for pattern in ('*.safetensors', '*.bin') for p in hf.glob(pattern)):
        raise FileNotFoundError(f'incomplete step-40 checkpoint: {hf}')
    manifest = {}
    for path in sorted(directory.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            manifest[path.relative_to(directory).as_posix()] = {
                'bytes': path.stat().st_size, 'sha256': digest}
    return manifest


def run_attempt(upstream, repo, volume_root, commit, *, method='is', seed=0,
                hourly_usd, preflight=False, app_id=None, workspace=EXPECTED_WORKSPACE):
    validate_request(method, seed, hourly_usd)
    if workspace != EXPECTED_WORKSPACE:
        raise ValueError('only the explicitly authorized workspace is permitted')
    upstream, repo, volume_root = map(Path, (upstream, repo, volume_root))
    if not preflight:
        # A hard preemption after the terminal commit but before the RPC return
        # must recover the finished attempt, never train that completed seed again.
        for previous_path in volume_root.glob(f'li-training-{method}-seed{seed}-*/run.json'):
            previous = json.loads(previous_path.read_text())
            if previous['status'] == 'completed':
                return previous
    started = utc_now()
    stamp = re.sub('[-:.]', '', started)
    run_id = f"li-{'build-preflight' if preflight else f'training-{method}-seed{seed}'}-{stamp}-{uuid4().hex[:12]}"
    attempt = volume_root / run_id
    attempt.mkdir(parents=True, exist_ok=False)
    record_path, log_path = attempt / 'run.json', attempt / 'run.log'
    start_clock, last_snapshot = time.monotonic(), float('-inf')
    record = {'run_id': run_id, 'kind': 'preflight' if preflight else 'training',
              'method': method, 'seed': seed, 'status': 'running', 'phase': 'provenance',
              'started_utc': started, 'finished_utc': None, 'wall_seconds': 0,
              'hourly_usd': hourly_usd, 'estimated_cost_usd': 0, 'workspace': workspace,
              'app_id': app_id, 'gpu_name': None, 'kernels': 'fa3_liger',
              'agreement_band_percentage_points': AGREEMENT_BAND_PP,
              'log_path': f'{run_id}/run.log', 'record_path': f'{run_id}/run.json',
              'evaluation_path': None, 'checkpoint_path': None,
              'resources': {'cpu_cores': CPU_CORES, 'memory_mib': MEMORY_MIB,
                            'gpu_request': None if preflight else 'H100!',
                            'timeout_seconds': TIMEOUT_SECONDS}}
    python = upstream / '.venv-tim/bin/python'
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'VIRTUAL_ENV': str(python.parent.parent),
           'PATH': str(python.parent) + os.pathsep + os.environ.get('PATH', ''),
           'PYTHONPATH': str(upstream / '.fa3') + os.pathsep + str(upstream),
           'FA3_PATH': str(upstream / '.fa3'), 'KERNELS': 'fa3_liger', 'N_GPUS': '1'}
    with log_path.open('x', buffering=1) as log:
        def emit(line):
            print(line, file=log, flush=True)
            print(line, flush=True)

        def snapshot(force=False):
            nonlocal last_snapshot
            now = time.monotonic()
            if not force and now - last_snapshot < 30:
                return
            record['wall_seconds'] = now - start_clock
            record['estimated_cost_usd'] = record['wall_seconds'] * hourly_usd / 3600
            record['last_heartbeat_utc'] = utc_now()
            log.flush()
            write_json(record_path, record)
            try:
                commit()
            except Exception as error:
                if force:
                    raise
                emit('Periodic Volume snapshot failed: ' + str(error))
            last_snapshot = now

        def command(argv):
            return logged_command(argv, upstream, env, emit, snapshot,
                                  start_clock + TIMEOUT_SECONDS - 120)

        try:
            emit(f'Starting {record["kind"]} {run_id}')
            snapshot(force=True)
            spec = json.loads((repo / CONFIG).read_text())
            head = command(['git', '-C', upstream, 'rev-parse', 'HEAD']).strip()
            record['upstream_commit'] = head
            record['upstream_diff'] = command(['git', '-C', upstream, 'diff', 'HEAD'])
            record['model_revision'] = spec['revision']
            if head != spec['upstream_commit']:
                raise ValueError('upstream HEAD differs from the pinned commit')
            if not any((upstream / '.fa3/flash_attn_3').glob('_C*.so')):
                raise FileNotFoundError('image has no compiled FlashAttention-3 extension')
            if preflight:
                command([python, '-c', 'import torch; assert not torch.cuda.is_available(); '
                         'print("CPU-only preflight confirmed")'])
            else:
                gpu = list(csv.reader(command(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                                               '--format=csv,noheader,nounits']).splitlines(),
                                      skipinitialspace=True))
                if len(gpu) != 1 or len(gpu[0]) != 3 or 'H100' not in gpu[0][0]:
                    raise ValueError(f'exactly one H100 is required; got {gpu}')
                record.update(gpu_name=gpu[0][0].strip(), gpu_memory_mib=int(gpu[0][1]),
                              driver_version=gpu[0][2].strip(), phase='fa3_check')
                snapshot(force=True)
                command([python, upstream / 'envs/fa3/check_fa3.py'])
                record['fa3_kernel_check'] = 'passed'
            with tempfile.TemporaryDirectory(prefix='li-training-') as scratch:
                out = Path(scratch)
                name = f'li_{method}_seed{seed}'
                arguments = ['--method', method, '--seed', str(seed), '--upstream', str(upstream),
                             '--out', str(out)]
                record['phase'] = 'dry_run' if preflight else 'train'
                snapshot(force=True)
                text = command([python, repo / WRAPPER, 'train', *arguments,
                                *(['--dry-run'] if preflight else [])])
                if preflight:
                    for required in ('flash_attention_3', 'trainer.total_training_steps=40',
                                     'actor_rollout_ref.rollout.n=8', 'data.train_batch_size=64'):
                        if required not in text:
                            raise ValueError(f'dry-run did not emit {required}')
                    (attempt / 'dry-run.txt').write_text(text + '\n')
                else:
                    record['phase'] = 'checkpoint'
                    checkpoint = out / name / 'ckpt/global_step_40'
                    manifest = checkpoint_manifest(checkpoint)
                    saved = attempt / name / 'ckpt/global_step_40'
                    shutil.copytree(checkpoint, saved)
                    if checkpoint_manifest(saved) != manifest:
                        raise IOError('Volume step-40 checkpoint copy differs from local files')
                    write_json(attempt / 'checkpoint-manifest.json', manifest)
                    record['checkpoint_path'] = f'{run_id}/{name}/ckpt/global_step_40'
                    record['phase'] = 'evaluate'
                    snapshot(force=True)
                    command([python, repo / DRIVER, repo / WRAPPER, 'evaluate', *arguments])
                    evaluation = out / name / 'evaluation.json'
                    record['evaluation'] = validate_evaluation(evaluation, method, seed, spec)
                    destination = attempt / name / 'evaluation.json'
                    destination.write_bytes(evaluation.read_bytes())
                    record['evaluation_path'] = f'{run_id}/{name}/evaluation.json'
                    for subdir in ('logs', 'samples'):
                        if (out / name / subdir).exists():
                            shutil.copytree(out / name / subdir, attempt / name / subdir)
            record.update(status='completed', phase='completed')
        except BaseException as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}')
            emit(record['error'])
            if not isinstance(error, Exception):
                raise
        finally:
            record['finished_utc'] = utc_now()
            log.flush()
            with log_path.open('rb') as source:
                record['log_sha256'] = hashlib.file_digest(source, 'sha256').hexdigest()
            snapshot(force=True)
    return record


def rename_project(upstream):
    from pathlib import Path

    path = Path(upstream) / "envs/verl-main-cu129/pyproject.toml"
    original = path.read_bytes()
    old = b'[project]\nname = "tim-verl-env"\n'
    if original.count(old) != 1:
        raise ValueError(f'{path}: expected [project] name = "tim-verl-env" in the pinned checkout')
    path.write_bytes(original.replace(old, b'[project]\nname = "verl-main-cu129-env"\n'))


def build_image(modal_module, repo):
    from scripts.li_fa3_build import compile_fa3

    revision = json.loads((repo / CONFIG).read_text())['upstream_commit']
    if not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('upstream_commit must be a full Git SHA')
    patch = inspect.getsource(rename_project) + f'\nrename_project({str(REMOTE_UPSTREAM)!r})'

    image = (modal_module.Image.from_registry('nvidia/cuda:12.9.1-devel-ubuntu24.04', add_python='3.12')
             .entrypoint([]).apt_install('git', 'ca-certificates').pip_install('uv==0.11.32')
             .run_commands(f'git clone -q https://github.com/Skylanding/Training-Inference-Mismatch.git {REMOTE_UPSTREAM}'
                           f' && git -C {REMOTE_UPSTREAM} checkout --detach {revision}')
             .dockerfile_commands('RUN ' + json.dumps(['python', '-c', patch]))
             .run_commands(f'cd {REMOTE_UPSTREAM} && bash envs/verl-main-cu129/build_env.sh && uv cache clean',
                           f'cd {REMOTE_UPSTREAM} && .venv-tim/bin/python scripts/build_countdown_data.py')
             .add_local_file(repo / 'scripts/li_fa3_build.py',
                             str(REMOTE_REPO / 'scripts/li_fa3_build.py'), copy=True)
             .env({'PYTHONPATH': str(REMOTE_REPO)})
             .run_function(compile_fa3, cpu=8, memory=65536, timeout=3600, include_source=False))
    for relative in (WRAPPER, CONFIG, DRIVER):
        image = image.add_local_file(repo / relative, str(REMOTE_REPO / relative))
    return image


def workspace_rates(preflight=False):
    prefix = [sys.executable, '-m', 'modal']
    profile = subprocess.check_output([*prefix, 'profile', 'current'], text=True).strip()
    if profile != EXPECTED_WORKSPACE:
        raise RuntimeError(f'active profile must be {EXPECTED_WORKSPACE}; observed {profile}')
    import modal
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != EXPECTED_WORKSPACE:
        raise RuntimeError('authenticated workspace differs from the authorized account')
    rates = json.loads(subprocess.check_output([*prefix, 'billing', 'rates', '--json'], text=True))
    hourly = CPU_CORES * float(rates['cpu_hour_cost']) + 32 * float(rates['mem_gib_hour_cost'])
    if not preflight:
        hourly += float(rates['gpu_hour_cost_h100'])
    return hourly, rates


def attempt_records(volume):
    records = []
    for entry in volume.iterdir('/', recursive=False):
        name = entry.path.strip('/')
        if name.startswith('li-training-'):
            try:
                records.append(json.loads(b''.join(volume.read_file(name + '/run.json'))))
            except FileNotFoundError:
                raise RuntimeError(f'attempt {name} has no record; recover before launching again')
    return records


def launch_guard(records, method, seed, retry):
    matching = [r for r in records if (r['method'], r['seed']) == (method, seed)]
    completed = [r for r in matching if r['status'] == 'completed']
    if completed:
        raise RuntimeError(f'finished run already exists; recover {completed[0]["run_id"]}, do not rerun')
    if any(r['status'] == 'running' for r in matching):
        raise RuntimeError('an attempt is still running or was preempted; inspect/recover it before a retry')
    failures = sum(r['status'] == 'failed' for r in matching)
    if failures >= 2 or (failures and not retry):
        raise RuntimeError('one explicit failure retry is permitted; inspect attempts before retrying')


def download_record(record, repo, volume):
    """Read from Volume, compare persisted record, and verify original log bytes."""
    run_id = record['run_id']
    persisted = b''.join(volume.read_file(record['record_path']))
    if json.loads(persisted) != record:
        raise ValueError('Volume attempt record differs from returned record')
    log = b''.join(volume.read_file(record['log_path']))
    if hashlib.sha256(log).hexdigest() != record['log_sha256']:
        raise ValueError('Volume log SHA-256 mismatch')
    folder = Path(repo) / 'runs/replication' / run_id
    folder.mkdir(parents=True, exist_ok=True)
    for relative, data in [('run.json', persisted), ('run.log', log)]:
        destination = folder / relative
        if destination.exists() and destination.read_bytes() != data:
            raise FileExistsError(destination)
        destination.write_bytes(data)
    if record['evaluation_path']:
        raw = b''.join(volume.read_file(record['evaluation_path']))
        if json.loads(raw) != record['evaluation']:
            raise ValueError('Volume evaluation differs from attempt record')
        name = f'li_{record["method"]}_seed{record["seed"]}'
        for parent in (folder, Path(repo) / 'runs/replication'):
            destination = parent / name / 'evaluation.json'
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and destination.read_bytes() != raw:
                raise FileExistsError(destination)
            destination.write_bytes(raw)
    print(f'Verified Volume artifacts: {folder}')
    return folder


try:
    import modal
except ModuleNotFoundError as error:
    if error.name != 'modal':
        raise
    modal = None


if modal is not None:
    app = modal.App('li-training-replication')
    cpu_app = modal.App('li-training-build-preflight')
    image = build_image(modal, Path(__file__).resolve().parents[1]) if modal.is_local() else None
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    resources = dict(image=image, cpu=CPU_CORES, memory=MEMORY_MIB,
                     timeout=TIMEOUT_SECONDS, volumes={str(VOLUME_ROOT): volume},
                     scaledown_window=2)

    @app.function(**resources, gpu='H100!')
    def train_evaluate(method, seed, hourly_usd, app_id=None):
        return run_attempt(REMOTE_UPSTREAM, REMOTE_REPO, VOLUME_ROOT, volume.commit,
                           method=method, seed=seed, hourly_usd=hourly_usd, app_id=app_id)

    @cpu_app.function(**resources)
    def build_preflight(hourly_usd, app_id=None):
        return run_attempt(REMOTE_UPSTREAM, REMOTE_REPO, VOLUME_ROOT, volume.commit,
                           hourly_usd=hourly_usd, preflight=True, app_id=app_id)

    @cpu_app.local_entrypoint()
    def preflight():
        hourly, rates = workspace_rates(preflight=True)
        record = build_preflight.remote(hourly, cpu_app.app_id)
        root = Path(__file__).resolve().parents[1]
        folder = download_record(record, root, volume)
        write_json(folder / 'billing-rates.json', rates)
        if record['status'] != 'completed':
            raise RuntimeError(record.get('error', 'CPU preflight failed'))
        print('CPU image build and published fa3_liger training dry-run PASS.')

    @app.local_entrypoint()
    def main(method: str, seed: int, retry: bool = False):
        hourly, rates = workspace_rates()
        validate_request(method, seed, hourly)
        launch_guard(attempt_records(volume), method, seed, retry)
        record = train_evaluate.remote(method, seed, hourly, app.app_id)
        root = Path(__file__).resolve().parents[1]
        folder = download_record(record, root, volume)
        write_json(folder / 'billing-rates.json', rates)
        if record['status'] != 'completed':
            raise RuntimeError(record.get('error', 'training failed'))
        print(f"{method} seed {seed}: accuracy={record['evaluation']['mean_accuracy']:.6%}, "
              f"wall={record['wall_seconds']:.2f}s, estimated cost=${record['estimated_cost_usd']:.4f}")
