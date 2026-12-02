"""Run the preregistered Count trajectory fallback after the published Fresh selection.

MODAL_PROFILE=second-modal modal run -m scripts.modal_count_trajectory
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import modal

from scripts import modal_genuine_lag as study

SELECTION = 'results/genuine-lag/fresh-screen/screen.json'
FRESH_TARGET = 'e8cbee04b8374a78932eb5597297b7fb/step-000064'
COUNT_TARGET = '448d078420934eb7ba7adaa2cfd2ef81/step-000064'
STEPS = (0, 48, 60, 63, 64)
BILLING_START = '2026-11-30'
BILLING_TAG = {'study': 'genuine-lag'}
app = modal.App('countdown-genuine-lag-count', tags=BILLING_TAG)
volume = modal.Volume.from_name(study.matrix.VOLUME_NAME)
collect = app.function(
    image=study.image, gpu='A10', cpu=(2, 2), memory=(16384, 16384),
    volumes={str(study.matrix.VOLUME_ROOT): volume}, retries=0, max_containers=4,
    startup_timeout=study.STARTUP_SECONDS, single_use_containers=True,
)(study.worker)


def job(trajectory, step, chunk):
    stage = 'screen' if trajectory == 'fresh' else 'fallback'
    return (stage, trajectory, 'discovery', step, 'screen', chunk)


def check_selection(report):
    if (report['trajectory'], report['panel'], report['target_checkpoint_id']) != ('fresh', 'discovery', FRESH_TARGET):
        raise ValueError('Expected the Fresh seed-101 discovery screen')
    rows = report['lags']
    if len(rows) != 4 or {r['lag'] for r in rows} != {1, 4, 16, 64}:
        raise ValueError('Expected all four distinct lags')
    if not (0 <= report['max_abs_self_log_weight'] <= .01):
        raise ValueError('Fresh self-rescore stop')
    for row in rows:
        if not all(type(row[key]) is bool for key in ('drift_pass', 'overlap_pass')):
            raise ValueError('Invalid gate result')
    if report['selected_lag'] is not None or any(r['drift_pass'] and r['overlap_pass'] for r in rows):
        raise ValueError('A passing Fresh lag excludes the Count fallback')


def receipt(vol, job_id):
    rec = study.get_json(vol, f'receipts/{study.shard_path(job_id)}.json')
    if rec is None:
        return None
    if (tuple(rec['job']) != job_id or rec['status'] != 'complete' or
            not math.isfinite(rec['estimated_worker_usd']) or rec['estimated_worker_usd'] < 0):
        raise RuntimeError(f'Invalid or unsuccessful receipt: {study.shard_path(job_id)}')
    return rec


def fresh_snapshot():
    if modal.Workspace.from_context().hydrate().name != 'acarmi':
        raise RuntimeError('Expected acarmi for the source read')
    metas = []
    total = 0
    for step in STEPS:
        for chunk in range(4):
            j = job('fresh', step, chunk)
            r = receipt(volume, j)
            if r is None:
                raise ValueError(f'Missing Fresh receipt at {study.shard_path(j)}')
            total += r['estimated_worker_usd']
            if step == 0:
                key = str(Path(study.ROOT)/study.shard_path(j)/'shard.json')
                metas.append(hashlib.sha256(b''.join(volume.read_file(key))).hexdigest())
    return dict(estimated_worker_usd=total, source_shard_sha256=metas)


def source_account():
    # Workspace selection stays inside an isolated SDK process. Only the summary
    # and four metadata hashes leave that process.
    env = {**os.environ, 'MODAL_PROFILE':'acarmi'}
    for key in ('MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET'):
        env.pop(key, None)
    out = subprocess.check_output([sys.executable, '-m', 'scripts.modal_count_trajectory',
                                  '--read-fresh'], cwd=study.REPO, env=env, text=True)
    return json.loads(out)


def check_imports(vol, expected_hashes):
    for chunk, expected in enumerate(expected_hashes):
        j = job('fresh', 0, chunk)
        prefix = str(Path(study.ROOT)/study.shard_path(j)) + '/'
        meta = b''.join(vol.read_file(prefix+'shard.json'))
        if hashlib.sha256(meta).hexdigest() != expected:
            raise ValueError(f'Imported shard {chunk} differs from acarmi')
        record = json.loads(meta)
        if (record['stage'], record['trajectory'], record['panel'], record['sampler_step'],
                record['target_checkpoint_id'], record['chunk']) != ('screen','fresh','discovery',0,FRESH_TARGET,chunk):
            raise ValueError('Incorrect imported source')
        entries = {Path(entry.path).name for entry in vol.listdir(prefix.rstrip('/'))}
        if entries != {'scores.npz', 'responses.jsonl', 'shard.json'}:
            raise ValueError(f'Incomplete imported shard {chunk}')
        # The existing collector checks both file hashes before reading any row
        # and compares the final response SHA-256 after Count-target rescoring.


def metered(profile):
    end = (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()
    data = subprocess.check_output(['modal','billing','report','--profile',profile,'--start',BILLING_START, '--end', end,
                                    '--resolution','h','--tag-names','study','--json'], text=True)
    total = 0
    for row in json.loads(data):
        tags = row.get('tags') or {}
        if isinstance(tags, str):
            tags = json.loads(tags)
        if tags.get('study') == BILLING_TAG['study']:
            total += float(row['cost'])
    if not math.isfinite(total) or total < 0:
        raise ValueError('Invalid metered cost')
    return total


def wave_budget(fresh, billed_fresh, count, billed_count, n, rate, timeout):
    # Metering lags until an hour ends. Cover live containers from launch and
    # reserve the full server-enforced timeout plus startup/termination margin.
    accounted = max(fresh, billed_fresh) + max(count, billed_count)
    reserved = n * rate * (timeout + study.STARTUP_SECONDS + 120) / 3600
    if timeout <= 0 or not math.isfinite(accounted + reserved) or accounted >= study.CAP or accounted + reserved > study.CAP:
        raise RuntimeError('Column 3 spending stop')
    return accounted, reserved


def collect_wave(step, commit, rate, fresh_cost, count_cost, imported_hashes):
    jobs = [job('count',step,c) for c in range(4)]
    pending = []
    completed = []
    for j in jobs:
        rec = receipt(volume, j)
        if rec is None:
            if study.get_json(volume, f'reservations/{study.shard_path(j)}.json') is not None:
                raise RuntimeError(f'Existing reservation without completion: {study.shard_path(j)}')
            pending.append(j)
        else:
            completed.append(rec)
    if not pending:
        return completed
    existing = count_cost + sum(r['estimated_worker_usd'] for r in completed)
    timeout = study.seconds_allowed(rate, 'screen')
    billed_fresh, billed_count = metered('acarmi'), metered('second-modal')
    prior, reserved = wave_budget(fresh_cost, billed_fresh, existing, billed_count, len(pending), rate, timeout)
    print(f'Count step {step}: USD {prior:.4f} accounted before wave, {reserved:.4f} maximum additional', flush=True)
    selection_sha = study.matrix._digest(study.REPO/SELECTION)
    with volume.batch_upload() as batch:
        for j in pending:
            reservation = dict(commit=commit, hourly_usd=rate, timeout=timeout, fresh_selection_sha256=selection_sha,
                               target=COUNT_TARGET, reused_shard_sha256=imported_hashes[j[-1]] if step==0 else None)
            buf = io.BytesIO(json.dumps(reservation).encode())
            batch.put_file(buf, f'{study.ROOT}/reservations/{study.shard_path(j)}.json')
    calls = {}
    pool = ThreadPoolExecutor(max_workers=len(pending))
    start = time.monotonic()
    try:
        for j in pending:
            call = collect.with_options(timeout=timeout).spawn(j,commit,rate)
            calls[pool.submit(call.get)] = call
            print(f'{study.shard_path(j)} {call.object_id}', flush=True)
        while calls:
            done, _ = wait(calls, timeout=60, return_when=FIRST_COMPLETED)
            for future in done:
                # A self-rescore failure or interrupted worker immediately cancels
                # its siblings. The untrained source runs only after all four pass.
                rec = future.result()
                completed.append(rec)
                calls.pop(future)
            if calls:
                current_worker = (time.monotonic() - start) * len(pending) * rate / 3600
                guard = max(fresh_cost,billed_fresh) + max(existing + current_worker,metered('second-modal'))
                if guard >= study.CAP:
                    raise RuntimeError('Column 3 spending stop')
    except BaseException:
        for call in calls.values():
            try:
                call.cancel(terminate_containers=True)
            except Exception as exc:
                print(f'Cancellation for {call.object_id}: {type(exc).__name__}', file=sys.stderr, flush=True)
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return completed


@app.local_entrypoint()
def main():
    commit = study.clean_commit()
    report = subprocess.check_output(['git','show',f'{commit}:{SELECTION}'], cwd=study.REPO)
    if report != (study.REPO/SELECTION).read_bytes():
        raise ValueError('Selection differs from the pushed commit')
    check_selection(json.loads(report))
    if modal.Workspace.from_context().hydrate().name != 'aryehcarmi':
        raise RuntimeError('Count fallback requires the aryehcarmi workspace')
    fresh = source_account()
    check_imports(volume, fresh['source_shard_sha256'])
    rates = json.loads(subprocess.check_output(['modal','billing','rates','--profile','second-modal','--json'], text=True))
    rate = study.matrix.hourly_rate(rates)
    count_cost = 0.
    for step in (64,0):
        records = collect_wave(step,commit,rate,fresh['estimated_worker_usd'],count_cost,fresh['source_shard_sha256'])
        if len(records) != 4 or any(x['status'] != 'complete' for x in records):
            raise RuntimeError(f'Incomplete Count fallback wave {step}')
        count_cost += sum(x['estimated_worker_usd'] for x in records)
        print(json.dumps(dict(completed_step=step, count_worker_usd=count_cost,
                              fresh_worker_usd=fresh['estimated_worker_usd'],
                              metered_usd=metered('acarmi')+metered('second-modal'))), flush=True)


if __name__ == '__main__' and sys.argv[1:] == ['--read-fresh']:
    print(json.dumps(fresh_snapshot()))
