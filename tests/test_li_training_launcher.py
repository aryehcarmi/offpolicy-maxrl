"""Offline contracts for the additive Li launcher, including stubbed Modal apps."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import pytest


REPO = Path(__file__).resolve().parents[1]


def load_file(path, modal_stub=None):
    spec = importlib.util.spec_from_file_location('_independent_li_launcher_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module, 'modal': modal_stub}):
        spec.loader.exec_module(module)
    return module


class StubImage:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return self
        return record


class StubApp:
    def __init__(self, name):
        self.name = name
        self.app_id = 'ap-fixture'
        self.functions = {}
        self.entrypoints = {}

    def function(self, **options):
        def register(fn):
            self.functions[fn.__name__] = (fn, options)
            fn.remote = lambda *args, **kwargs: pytest.fail('unexpected remote call')
            return fn
        return register

    def local_entrypoint(self):
        def register(fn):
            self.entrypoints[fn.__name__] = fn
            return fn
        return register


def modal_stub(local):
    image = StubImage()
    volume = SimpleNamespace(commit=lambda: None)
    modal = SimpleNamespace(
        App=StubApp, is_local=lambda: local,
        Image=SimpleNamespace(from_registry=lambda *args, **kwargs:
                              image.from_registry(*args, **kwargs)),
        Volume=SimpleNamespace(from_name=lambda *args, **kwargs: volume))
    return modal, image


@pytest.mark.parametrize('local', [True, False])
def test_apps_are_separate_and_only_training_requests_one_exact_h100(local):
    modal, image = modal_stub(local)
    module = load_file(REPO / 'scripts/modal_li_training.py', modal)
    assert module.app.name == 'li-training-replication'
    assert module.cpu_app.name == 'li-training-build-preflight'
    assert set(module.app.functions) == {'train_evaluate'}
    assert set(module.cpu_app.functions) == {'build_preflight'}
    gpu = module.app.functions['train_evaluate'][1]
    cpu = module.cpu_app.functions['build_preflight'][1]
    assert gpu['gpu'] == 'H100!'
    assert 'gpu' not in cpu
    for resources in (gpu, cpu):
        assert resources['timeout'] == 7200
        assert resources['cpu'] == 8
        assert resources['memory'] == 32768
        assert set(resources['volumes']) == {'/li-runs'}
    if local:
        build = [c for c in image.calls if c[0] == 'run_function']
        assert len(build) == 1 and build[0][1][0].__name__ == 'compile_fa3'
        assert 'gpu' not in build[0][2]
        assert build[0][2]['memory'] == 65536
        mounts = {str(c[1][0].relative_to(REPO)) for c in image.calls if c[0] == 'add_local_file'}
        assert mounts == {module.WRAPPER, module.CONFIG, module.DRIVER, 'scripts/li_fa3_build.py'}
    else:
        assert image.calls == []


@pytest.mark.parametrize('local', [True, False])
def test_real_pinned_sdk_accepts_launcher_and_build_function(monkeypatch, local):
    import modal

    monkeypatch.setattr(modal, 'is_local', lambda: local)
    module = load_file(REPO / 'scripts/modal_li_training.py', modal)
    assert module.app.name == 'li-training-replication'
    assert module.cpu_app.name == 'li-training-build-preflight'


@pytest.fixture
def fixture_attempt(tmp_path, monkeypatch):
    module = load_file(REPO / 'scripts/modal_li_training.py')
    upstream, repo, volume_root = (tmp_path / name for name in ('upstream', 'repo', 'volume'))
    interpreter = upstream / '.venv-tim/bin/python'
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    extension = upstream / '.fa3/flash_attn_3/_C.fixture.so'
    extension.parent.mkdir(parents=True)
    extension.write_bytes(b'fixture extension')
    spec = json.loads((REPO / module.CONFIG).read_text())
    config = repo / module.CONFIG
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps(spec))
    bins = tmp_path / 'bin'
    bins.mkdir()
    git = bins / 'git'
    git.write_text(f'#!/bin/sh\ncase " $* " in *" rev-parse "*) echo {spec["upstream_commit"]} ;; *" diff "*) exit 0 ;; *) exit 1 ;; esac\n')
    git.chmod(0o755)
    gpu = bins / 'nvidia-smi'
    gpu.write_text('#!/bin/sh\necho "${FIXTURE_GPU:-NVIDIA H100 80GB HBM3}, 81559, 610.57.04"\n')
    gpu.chmod(0o755)
    monkeypatch.setenv('PATH', str(bins) + ':' + os.environ['PATH'])
    check = upstream / 'envs/fa3/check_fa3.py'
    check.parent.mkdir(parents=True)
    check.write_text('import os\nprint("fixture kernel check")\n'
                     'raise SystemExit(1 if os.environ.get("FIXTURE_FAILURE")=="kernel" else 0)\n')
    torch = upstream / 'torch.py'
    torch.write_text('class cuda:\n    @staticmethod\n    def is_available(): return False\n')
    wrapper = repo / module.WRAPPER
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text(textwrap.dedent('''
        import argparse,json,os
        from pathlib import Path
        parser=argparse.ArgumentParser()
        parser.add_argument('action')
        parser.add_argument('--method')
        parser.add_argument('--seed',type=int)
        parser.add_argument('--upstream')
        parser.add_argument('--out',type=Path)
        parser.add_argument('--dry-run',action='store_true')
        args=parser.parse_args()
        assert os.environ['KERNELS']=='fa3_liger'
        assert os.environ['N_GPUS']=='1'
        failure=os.environ.get('FIXTURE_FAILURE')
        if args.dry_run:
            print('flash_attention_3 trainer.total_training_steps=40 actor_rollout_ref.rollout.n=8 data.train_batch_size=64')
        elif args.action=='train':
            if failure=='train': raise RuntimeError('fixture training failed')
            if failure!='missing_checkpoint':
                ckpt=args.out/f'li_{args.method}_seed{args.seed}/ckpt/global_step_40/actor/huggingface'
                ckpt.mkdir(parents=True)
                (ckpt/'config.json').write_text('{}')
                (ckpt/'model.safetensors').write_bytes(b'fixture model weights')
        else:
            if failure=='evaluate': raise RuntimeError('fixture evaluation failed')
            spec=json.loads((Path(__file__).parents[1]/'configs/replication/li_frozen.json').read_text())
            result={'method':args.method,'training_seed':args.seed,
                    'upstream_commit':spec['upstream_commit'],'model_revision':spec['revision'],
                    'n_prompts':64,'n_completions':512,'mean_accuracy':.25,
                    'evaluation_settings':{'n_prompts':64,'n_samples':8,'seed':0},
                    'published_fraction':spec['reported_accuracy'][args.method]}
            dest=args.out/f'li_{args.method}_seed{args.seed}/evaluation.json'
            dest.write_text(json.dumps(result))
    ''').lstrip())
    driver = repo / module.DRIVER
    driver.write_bytes((REPO / module.DRIVER).read_bytes())
    snapshots = []

    def commit():
        snapshots.append({p.relative_to(volume_root).as_posix(): p.read_bytes()
                          for p in volume_root.rglob('*') if p.is_file()})

    return module, upstream, repo, volume_root, commit, snapshots


def run(fixture, **kwargs):
    module, upstream, repo, root, commit, _ = fixture
    return module.run_attempt(upstream, repo, root, commit, hourly_usd=4.5844, **kwargs)


@pytest.mark.parametrize('method,seed', [('is', 0), ('is_sc', 2)])
def test_training_then_evaluation_saves_verified_step40_and_durable_record(fixture_attempt, method, seed):
    module, _, _, root, _, snapshots = fixture_attempt
    record = run(fixture_attempt, method=method, seed=seed, app_id='ap-own')
    assert record['status'] == 'completed'
    assert record['fa3_kernel_check'] == 'passed'
    assert record['evaluation']['mean_accuracy'] == .25
    assert record['app_id'] == 'ap-own'
    assert record['estimated_cost_usd'] == pytest.approx(record['wall_seconds'] * 4.5844 / 3600)
    assert record['agreement_band_percentage_points'] == 5.5
    assert len(snapshots) >= 4
    assert json.loads(snapshots[-1][record['record_path']]) == record
    raw_log = snapshots[-1][record['log_path']]
    assert hashlib.sha256(raw_log).hexdigest() == record['log_sha256']
    assert raw_log.index(b'fixture kernel check') < raw_log.index(b' train ') < raw_log.index(b' evaluate ')
    manifest = json.loads((root / record['run_id'] / 'checkpoint-manifest.json').read_text())
    assert module.checkpoint_manifest(root / record['checkpoint_path']) == manifest
    assert (root / record['evaluation_path']).is_file()


def test_cpu_dry_run_does_not_invoke_kernel_check_or_train(fixture_attempt):
    record = run(fixture_attempt, preflight=True)
    assert record['status'] == 'completed'
    assert record['checkpoint_path'] is None and record['evaluation_path'] is None
    root = fixture_attempt[3]
    log = (root / record['log_path']).read_text()
    assert '--dry-run' in log and 'CPU-only preflight confirmed' in log
    assert 'fixture kernel check' not in log
    assert not list(root.rglob('evaluation.json'))


@pytest.mark.parametrize('failure,phase', [('kernel', 'fa3_check'), ('train', 'train'),
                                           ('missing_checkpoint', 'checkpoint'), ('evaluate', 'evaluate')])
def test_failures_are_committed_and_later_stages_do_not_run(fixture_attempt, monkeypatch, failure, phase):
    monkeypatch.setenv('FIXTURE_FAILURE', failure)
    record = run(fixture_attempt)
    assert record['status'] == 'failed' and record['phase'] == phase
    assert 'error' in record
    assert json.loads(fixture_attempt[-1][-1][record['record_path']]) == record
    assert record['evaluation_path'] is None
    if phase == 'evaluate':
        assert record['checkpoint_path'] is not None


def test_non_h100_fails_before_training(fixture_attempt, monkeypatch):
    monkeypatch.setenv('FIXTURE_GPU', 'NVIDIA H200')
    record = run(fixture_attempt)
    assert record['status'] == 'failed'
    assert 'exactly one H100' in record['error']


def test_remote_redelivery_recovers_a_finished_seed_without_training_again(fixture_attempt):
    first = run(fixture_attempt)
    assert first['status'] == 'completed'
    count = len(fixture_attempt[-1])
    second = run(fixture_attempt)
    assert second == first
    assert len(fixture_attempt[-1]) == count


def test_fa3_build_fix_selects_one_gnu_toolchain_without_changing_upstream(monkeypatch):
    import subprocess
    from scripts.li_fa3_build import compile_fa3

    calls = []
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs: calls.append((args, kwargs)))
    compile_fa3()
    assert calls[0][0][0] == ['/usr/bin/g++', '--version']
    assert calls[1][0][0] == ['bash', 'envs/fa3/build_fa3.sh']
    env = calls[1][1]['env']
    assert env['CC'] == '/usr/bin/gcc'
    assert env['CXX'] == env['CUDAHOSTCXX'] == '/usr/bin/g++'
    assert env['MAX_JOBS'] == '8'


@pytest.mark.parametrize('method,seed,rate', [('bad', 0, 1), ('is', 3, 1), ('is', True, 1),
                                            ('is', 0, -1), ('is', 0, float('nan')),
                                            ('is', 0, float('inf')), ('is', 0, True)])
def test_invalid_requests_rejected(method, seed, rate):
    module = load_file(REPO / 'scripts/modal_li_training.py')
    with pytest.raises(ValueError):
        module.validate_request(method, seed, rate)


def test_guard_forbids_finished_runs_duplicates_and_more_than_one_failure_retry():
    module = load_file(REPO / 'scripts/modal_li_training.py')
    record = {'method': 'is', 'seed': 0, 'status': 'completed', 'run_id': 'completed-id'}
    with pytest.raises(RuntimeError, match='do not rerun'):
        module.launch_guard([record], 'is', 0, True)
    record['status'] = 'running'
    with pytest.raises(RuntimeError, match='preempted'):
        module.launch_guard([record], 'is', 0, True)
    record['status'] = 'failed'
    with pytest.raises(RuntimeError, match='retry'):
        module.launch_guard([record], 'is', 0, False)
    module.launch_guard([record], 'is', 0, True)
    with pytest.raises(RuntimeError, match='retry'):
        module.launch_guard([record, dict(record)], 'is', 0, True)
    module.launch_guard([record], 'is_sc', 0, False)


def test_volume_download_checks_hash_and_evaluation_and_produces_summary_layout(fixture_attempt, tmp_path):
    module, _, _, _, _, snapshots = fixture_attempt
    record = run(fixture_attempt)
    persisted = snapshots[-1]
    volume = SimpleNamespace(read_file=lambda path: iter([persisted[path]]))
    folder = module.download_record(record, tmp_path, volume)
    assert hashlib.sha256((folder / 'run.log').read_bytes()).hexdigest() == record['log_sha256']
    summary_input = tmp_path / 'runs/replication/li_is_seed0/evaluation.json'
    assert json.loads(summary_input.read_text()) == record['evaluation']
    persisted[record['log_path']] += b'corruption'
    with pytest.raises(ValueError, match='SHA-256'):
        module.download_record(record, tmp_path / 'other', volume)


def test_evaluation_driver_closes_only_owned_engine_and_restores_argv(monkeypatch):
    driver = load_file(REPO / 'scripts/li_evaluation_process.py')
    calls = []
    core = SimpleNamespace(shutdown=lambda **kw: calls.append(('shutdown', kw)))
    engines = SimpleNamespace(_SHARED=SimpleNamespace(samplers={
        'bf16': SimpleNamespace(llm_engine=SimpleNamespace(engine_core=core))}))
    monkeypatch.setitem(sys.modules, 'tim.measure.engines', engines)
    monkeypatch.setattr(driver.runpy, 'run_path', lambda path, **kw: calls.append(('wrapper', path, list(sys.argv))))
    original = sys.argv
    driver.run_evaluation(Path('/fixture/li_replication.py'), ['evaluate', '--method', 'is'])
    assert sys.argv is original
    assert calls[0][0] == 'wrapper'
    assert calls[0][2] == ['/fixture/li_replication.py', 'evaluate', '--method', 'is']
    assert calls[1] == ('shutdown', {'timeout': 30})
