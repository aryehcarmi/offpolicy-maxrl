"""Collect immutable genuine-lag shards on the matrix Volume, one wave at a time.

Run from a clean, pushed genuine-lag checkout using the Modal CLI as a module:
MODAL_PROFILE=acarmi modal run -m scripts.modal_genuine_lag --phase pilot
"""
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts import modal_countdown as matrix

REPO = Path(__file__).resolve().parents[1]
ROOT = 'genuine-lag'
PILOT = ('screen', 'fresh', 'discovery', 64, 'screen', 0)
FREEZE = '10a11a6799bc42fceebfc80d412b9e1ec9ee0d5c003d1158746ed79aa4f6a2ab'
ATTEMPTS = {
    ('fresh', 'discovery'): 'matrix-20261129T140026580790Z-5218129e03f4',
    ('fresh', 'confirmation'): 'matrix-20261129T140028709863Z-6d40c7b79415',
    ('count', 'discovery'): 'matrix-20261129T140441362018Z-35f59ab55ba8',
    ('count', 'confirmation'): 'matrix-20261129T140444730503Z-f991b6764c00',
}
CAP = 200
# Reserve one of eight GPUs for the separate matrix-test baseline.
WORKERS = 7
STARTUP_SECONDS = 300
# Twenty screen shards, eight possible fallback shards, sixteen full rate shards
# and sixteen double-sized vector shards. Receipts and claims are create-only.
UNITS = 20 + 8 + 16 + 2 * 16


def shard_path(job):
    stage, trajectory, panel, step, pool, chunk = job
    return Path(stage, trajectory, panel, f'step-{step:06d}', pool, f'chunk-{chunk}')


def seconds_allowed(rate, pool):
    """Upper bound per unique shard, including server startup and termination margin."""
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError('Invalid worker price')
    units = 2 if pool in ('candidate', 'reference') else 1
    return math.floor((CAP - 2) * units / UNITS * 3600 / rate) - STARTUP_SECONDS - 120


def pinned_checkpoints(vol, trajectory, panel, steps):
    name = ATTEMPTS[trajectory, panel]
    folder, rec = matrix._attempt_input(vol, name, {'matrix'}, 'A10', 'genuine-lag')
    matrix._check_source_record(folder, rec)
    seed = {'discovery': 101, 'confirmation': 102}[panel]
    if (rec['matrix_stage'], rec['method'], rec['seed'], rec['freeze_sha256']) != ('main', trajectory, seed, FREEZE):
        raise ValueError('Mismatched main attempt, trajectory, seed or freeze')
    if matrix._digest(vol / 'matrix/frozen.json') != FREEZE:
        raise ValueError('Matrix freeze mismatch')
    matrix._check_files(folder, rec, ['run.json'])
    run = json.loads((folder/'output/run.json').read_text())
    if (run['config']['method'], run['config']['seed'], run['manifest_sha256']) != (trajectory, seed, matrix.MANIFEST_SHA256):
        raise ValueError('Invalid main run identity')
    paths = {}
    for step in set(steps) - {0}:
        tag = f'step-{step:06d}'
        prefix = f'output/checkpoints/{tag}/'
        path = folder / prefix
        inventory = {k for k in rec['sha256'] if k.startswith(prefix)}
        found = {str(p.relative_to(folder)) for p in path.rglob('*') if p.is_file()}
        if not inventory or found != inventory:
            raise ValueError(f'Checkpoint inventory mismatch for {name}/{tag}')
        matrix._check_files(folder, rec, [k.removeprefix('output/') for k in sorted(inventory)])
        marker = json.loads((path/'maxrl_checkpoint.json').read_text())
        identity = f"{run['run_id']}/{tag}"
        if identity not in rec['verified_checkpoints'] or marker['checkpoint_id'] != identity or marker['prompt'] != run['prompt']:
            raise ValueError(f'Unverified matrix checkpoint {identity}')
        paths[step] = path
    return paths


def project(pilot, rate, repo=REPO):
    """Allow for the fallback, vector scores, cold starts and the deferred model check."""
    timings = pilot['elapsed_seconds']
    sampling = timings['sampling'] / 2048
    rescoring = timings['scoring'] / 2048
    # Midpoint used 8 puzzles x (64,64,128) draws and the identical score_rows.
    table = repo / 'results/midway/midpoint-lr-1.5e-7/scores/resources.csv'
    with table.open() as stream:
        score_time = {r['phase']: float(r['seconds']) for r in csv.DictReader(stream)}
    vector_time = max(score_time['initial']/512, score_time['current']/512, score_time['reference']/1024)
    # Reserve two times the slower per-row measurement for target vector scoring.
    # Charge every shard the observed cold-start/verification/publication overhead.
    vector_time = 2 * max(vector_time, rescoring)
    cold = max(0, pilot['worker_seconds'] - timings['sampling'] - timings['scoring'])
    # The 8,192 stale fallback rows are rescored, with no new generation.
    gen_draws = 40960 + 8192 + 98304
    log_draws = 40960 + 2 * 8192
    vector_draws = 65536
    # Eight candidate/reference batches per panel, six methods, plus the reference.
    # Budget 32-puzzle-equivalent passes for 20 shuffled assignments: extrapolate
    # from the entire 8-puzzle, five-method midpoint full check including I/O.
    with (repo/'results/midway/midpoint-lr-1.5e-7/full-initial-N8/resources.csv').open() as stream:
        full_time = next(float(r['seconds']) for r in csv.DictReader(stream) if r['phase'] == 'total')
    check = full_time * (32/8) * 8 * 2 * (26/5)
    totals = dict(sampling=gen_draws*sampling, screen_log_weights=log_draws*rescoring,
                  vectors=vector_draws*vector_time, worker_overhead=60*cold, deferred_model_check=check)
    usd = sum(totals.values())*rate/3600
    return dict(component_seconds=totals, hourly_usd=rate, projected_usd=usd, proceed=usd <= CAP)


def put_new(volume, key, value):
    with volume.batch_upload() as batch:
        batch.put_file(io.BytesIO(json.dumps(value, allow_nan=False).encode()), f'{ROOT}/{key}')


def get_json(volume, key):
    try:
        raw = b''.join(volume.read_file(f'{ROOT}/{key}'))
    except FileNotFoundError:
        return None
    return json.loads(raw)


def worker(job, commit, rate):
    import modal
    start = time.monotonic()
    stage, trajectory, panel, step, pool, chunk = job
    path = shard_path(job)
    vol = matrix.VOLUME_ROOT
    volume = modal.Volume.from_name(matrix.VOLUME_NAME)
    # Reject platform redelivery before loading a checkpoint or generating a draw.
    put_new(volume, f'owners/{path}.json', {'call': modal.current_function_call_id()})
    volume.reload()
    outcome = dict(job=job, commit=commit, hourly_usd=rate)
    try:
        if matrix.gpu_type(matrix._gpu_name()) != 'A10':
            raise RuntimeError('Expected exactly one A10')
        paths = pinned_checkpoints(vol, trajectory, panel, [step, 64])
        if matrix._digest(vol/'data/manifest.json') != matrix.MANIFEST_SHA256:
            raise ValueError('Matrix data manifest mismatch')
        # Keep the collector in the locked training virtual environment. Copy completed
        # files into a same-parent temporary directory before the single public rename.
        from tempfile import TemporaryDirectory
        import shutil
        with TemporaryDirectory() as tmp:
            binary = matrix.REMOTE_REPO/'.venv/bin/python'
            cmd = [str(binary), '-m', 'maxrl.genuine_lag_collect', '--root', tmp,
                   '--manifest', str(vol/'data/manifest.json'), '--stage', stage,
                   '--trajectory', trajectory, '--panel', panel, '--sampler-step', str(step),
                   '--pool', pool, '--chunk', str(chunk), '--target-checkpoint', str(paths[64]),
                   '--commit', commit]
            if step not in (0, 64):
                cmd += ['--sampler-checkpoint', str(paths[step])]
            if stage == 'fallback' and step == 0:
                cmd += ['--reuse-screen-shard', str(vol/ROOT/shard_path(('screen','fresh','discovery',0,'screen',chunk)))]
            subprocess.run(cmd, cwd=matrix.REMOTE_REPO, check=True)
            src = Path(tmp)/path
            dest = vol/ROOT/path
            meta = json.loads((src/'shard.json').read_text())
            dest.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=dest.parent) as scratch:
                staged = Path(scratch)/'staged'
                shutil.copytree(src, staged)
                for key, expected in meta['sha256'].items():
                    if matrix._digest(staged/key) != expected:
                        raise IOError(f'Shard copy failed SHA-256 verification for {key}')
                if dest.exists():
                    raise FileExistsError(dest)
                staged.rename(dest)
            volume.commit()
        outcome.update(status='complete', elapsed_seconds=meta['elapsed_seconds'])
    except BaseException as error:
        outcome.update(status='failed', error=str(error))
        raise
    finally:
        outcome['worker_seconds'] = time.monotonic()-start
        outcome['estimated_worker_usd'] = outcome['worker_seconds']*rate/3600
        put_new(volume, f'receipts/{path}.json', outcome)
    return outcome


import modal
app = modal.App('countdown-genuine-lag', tags={'study':'genuine-lag'})
vol = modal.Volume.from_name(matrix.VOLUME_NAME)
image = matrix.build_image(REPO) if modal.is_local() else None
# One function handles every collection phase; each container handles a single input.
collect_one = app.function(image=image, gpu='A10', cpu=(2,2), memory=(16384,16384),
                           volumes={str(matrix.VOLUME_ROOT):vol}, retries=0, max_containers=WORKERS,
                           startup_timeout=STARTUP_SECONDS, single_use_containers=True)(worker)


def clean_commit():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=REPO, text=True).strip()
    commit = git('rev-parse', 'HEAD')
    remote = git('ls-remote', 'origin', 'refs/heads/genuine-lag').split()
    if git('status','--porcelain') or len(remote) != 2 or remote[0] != commit:
        raise RuntimeError('Use the clean genuine-lag commit pushed to origin')
    return commit


@app.local_entrypoint()
def main(phase: str = 'pilot', wave: int = 0):
    if phase not in ('pilot','screen'):
        raise ValueError('Choose pilot or screen')
    commit = clean_commit()
    if modal.Workspace.from_context().hydrate().name != 'acarmi':
        raise ValueError('Fresh screen requires workspace acarmi')
    rates = json.loads(subprocess.check_output(['modal','billing','rates','--json'], text=True))
    rate = matrix.hourly_rate(rates)
    pilot_path = shard_path(PILOT)
    if phase == 'pilot':
        if wave:
            raise ValueError('Pilot has exactly one shard')
        jobs = [PILOT]
    else:
        pilot = get_json(vol, f'receipts/{pilot_path}.json')
        if not pilot or pilot.get('status') != 'complete':
            raise ValueError('A completed pilot is required')
        projection = project(pilot, rate)
        print(json.dumps(projection), flush=True)
        if not projection['proceed']:
            raise RuntimeError('Whole-column projection exceeds $200')
        # Finish all target self-checks before collecting the stale pools.
        waves = [[('screen','fresh','discovery',64,'screen',c) for c in range(1,4)]]
        stale = [('screen','fresh','discovery',step,'screen',c) for step in (63,60,48,0) for c in range(4)]
        waves.extend(stale[i:i+WORKERS] for i in range(0,len(stale),WORKERS))
        if wave not in range(len(waves)):
            raise ValueError('Unknown screen wave')
        for previous in sum(waves[:wave], []):
            receipt = get_json(vol, f'receipts/{shard_path(previous)}.json')
            if not receipt or receipt.get('status') != 'complete':
                raise RuntimeError(f'Incomplete previous wave: {shard_path(previous)}')
        jobs = waves[wave]
    # Claim the whole wave as one no-overwrite Volume transaction. Prevents duplicate
    # clients submitting a GPU job or two waves overlapping after a disconnection.
    with vol.batch_upload() as batch:
        for job in jobs:
            reservation = dict(commit=commit, hourly_usd=rate, timeout=seconds_allowed(rate, job[4]))
            if reservation['timeout'] <= 0:
                raise ValueError('Current machine rate exceeds the reserved budget')
            batch.put_file(io.BytesIO(json.dumps(reservation).encode()), f'{ROOT}/reservations/{shard_path(job)}.json')
    calls = []
    try:
        for job in jobs:
            call = collect_one.with_options(timeout=seconds_allowed(rate,job[4])).spawn(job,commit,rate)
            calls.append(call)
            print(f'{shard_path(job)} {call.object_id}', flush=True)
        for call in calls:
            result = call.get()
            print(json.dumps(result, allow_nan=False), flush=True)
            if phase == 'pilot':
                print(json.dumps(project(result,rate)), flush=True)
    except BaseException:
        for call in calls:
            call.cancel(terminate_containers=True)
        raise
