"""Run one fixed column-2 panel on one A10, with a measured whole-study cost gate.

MODAL_PROFILE=acarmi modal run -m scripts.modal_full_model --panel discovery --pack /path/to/pack

Scientific calls use standard placement and verify the actual NVIDIA A10 before replay.
The cumulative $50 cap includes previous workers and settled reservations.

--compact selects the matrix worker's two physical cores and 16 GiB of host RAM.
The local SSD check, requested GPU verification and one-batch projection apply.
"""

from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import modal

from scripts import modal_countdown as matrix

REPO = Path(__file__).resolve().parents[1]
RESULT = Path('results/mechanism/full-model')
PREFIX = 'mechanism/full-model'
STUDY = 'column2-full-model-check'
CPU = 12
MEMORY_GIB = 96
CAP = 50.0
DIAGNOSTIC_CAP = .30
COMPACT_CPU = 2
COMPACT_RAM = 16
STARTUP = 240
TEARDOWN = 90
MARGIN_USD = 0.05   # Covers network return of bounded-size JSON/CSV artifacts.
PACK_FILES = {'pack.json', 'successes.jsonl', 'rms.npz'}
app = modal.App('countdown-column2-full-model', tags={'study': STUDY})
volume = modal.Volume.from_name(matrix.VOLUME_NAME)
image = matrix.build_image(REPO) if modal.is_local() else None


def utc():
    return datetime.now(timezone.utc).isoformat()


def number(value, name):
    n = float(value)
    if not math.isfinite(n) or n < 0:
        raise ValueError(f'Invalid {name}: {value}')
    return n


def hourly_rate(card, cpu=CPU, memory=MEMORY_GIB):
    return (number(card['gpu_hour_cost_a10g'], 'A10 hourly rate') +
            cpu * number(card['cpu_hour_cost'], 'CPU hourly rate') +
            memory * number(card['mem_gib_hour_cost'], 'RAM hourly rate'))


def seconds_available(prior, rate, diagnostic=False):
    allowance = min(CAP - prior, DIAGNOSTIC_CAP) if diagnostic else CAP - prior
    if rate <= 0 or allowance <= 0:
        raise RuntimeError('Full-model cost limit reached')
    seconds = math.floor((allowance - MARGIN_USD) * 3600 / rate) - STARTUP - TEARDOWN
    if seconds <= 0:
        raise RuntimeError('Insufficient full-model budget for a new worker')
    return min(seconds, 24 * 3600)


def projection(panel, pilot, wall_seconds, rate, prior, memory_gib, ram_rate):
    """Extrapolate each measured phase; discovery stands in for the unopened second panel."""
    phases = {name: number(pilot['phase_seconds'][name], name)
              for name in ('setup', 'candidate', 'reference', 'gram', 'accumulate')}
    def counts(key, pool):
        values = pilot[key][pool]
        limit = 32 if key == 'n_nonempty' else 256
        if len(values) != 8 or any(type(v) is not int or not 0 <= v <= limit for v in values):
            raise ValueError(f'Invalid {pool} {key} in pilot')
        return values

    c = counts('n_successes', 'candidate')
    r = counts('n_successes', 'reference')
    k = counts('n_nonempty', 'candidate')
    if min(c[0], r[0], k[0]) == 0:
        raise RuntimeError('First batch has insufficient occupied groups to project the remaining work')
    # Candidate work includes both backprop per success and a vector write per occupied puzzle.
    candidate = sum(max(c[i] / c[0], k[i] / k[0]) for i in range(1, 8)) * phases['candidate']
    reference = sum(r[1:]) / r[0] * phases['reference']
    # Include the cross-batch final Gram of up to 32 puzzle means and the reference,
    # and the second pass over the first batch once the full reference is available.
    widths = [1 + n for n in k]
    gram_factor = 1 + sum(x*x for x in widths[1:]) / widths[0]**2 + (33 / widths[0])**2
    gram = gram_factor * phases['gram']
    # A later accumulator update reads the old vector as well as writing the new one.
    accumulate = 2 * sum(k[1:]) / k[0] * phases['accumulate']
    tail = (candidate + reference + gram + accumulate + phases['setup']) * 1.15
    panels = 2 if panel == 'discovery' else 1
    registered = prior + panels * ((wall_seconds + tail + TEARDOWN) * rate / 3600 + MARGIN_USD)
    # The 64-batch extension repeats both complete collections of stored gradients.
    # Estimate its occupancy from the eight registered batches; do not open extension inputs.
    # A slabbed run retains one batch of full vectors, puzzle sums and reference helpers.
    cal = pilot['calibration']
    vec = pilot['gradient_bytes']
    cells = min(64*32, math.ceil(8*sum(k)*1.15))
    spool = cells * vec
    headroom = 70*vec + 8*1024**3
    slabs = math.ceil(spool/(3*1024**4-headroom))
    disk_gib = math.ceil((headroom+spool/slabs)/1024**3)
    ext_rate = rate + max(0, math.ceil(disk_gib/20)-memory_gib)*ram_rate
    candidate64 = 8*(phases['candidate'] + candidate)*slabs
    reference64 = 8*(phases['reference'] + reference)
    registered_grams64 = phases['gram']*(8*sum(x*x for x in widths)/widths[0]**2 + (33/widths[0])**2)
    accumulate64 = 8*(phases['accumulate'] + accumulate)
    # Each tile benchmark includes puzzle mixing, FP64 Gram and host transfers.
    # Include another two reads and one write per spilled coordinate, capped at
    # 0.5 GiB/s even if this worker's cold SSD experiment measures a higher rate.
    best = min(cal['fp64_tile_seconds'], key=cal['fp64_tile_seconds'].get)
    cross_gram = math.ceil((vec//4)/cal['tile_width'])*cal['fp64_tile_seconds'][best]
    read = min(cal['disk_read_bytes_per_second'], .5*1024**3)
    write = min(cal['disk_write_bytes_per_second'], .5*1024**3)
    spool_io = spool*(2/read + 1/write)
    ext_components = dict(candidate=candidate64, reference=reference64, registered_grams=registered_grams64,
                          accumulate=accumulate64, cross_batch_gram=cross_gram, spool_io=spool_io,
                          startup_finish=max(0,wall_seconds-sum(phases.values()))+2*phases['setup']+TEARDOWN)
    extension = 2*(sum(ext_components.values())*1.25*ext_rate/3600 + MARGIN_USD)
    projected = registered + extension
    if not math.isfinite(projected):
        raise ValueError('Nonfinite whole-study cost estimate')
    return dict(panel=panel, accounted_prior_usd=prior, hourly_usd=rate, pilot_wall_seconds=wall_seconds,
                remaining_this_panel_seconds=tail, panels_estimated=panels, projected_usd=projected,
                registered_projected_usd=registered, extension_projected_usd=extension,
                extension=dict(batches_per_panel=64, panels=2, estimated_cells=cells, spooled_bytes=spool,
                   storage_gib=disk_gib, parameter_slabs=slabs, hourly_usd=ext_rate, gram_device=best,
                   per_panel_seconds_before_25pct_margin=ext_components),
                cap_usd=CAP, proceed=projected <= CAP,
                remainder_seconds_before_15pct_margin=dict(candidate=candidate, reference=reference,
                    gram=gram, accumulate=accumulate, model_reload=phases['setup']))


def hashes(payload):
    return {name: hashlib.sha256(raw).hexdigest() for name, raw in payload.items()}


def source_hashes(repo):
    # The runtime installs the src tree from this image. Include helpers imported
    # transitively as well as the two scripts that construct and execute the worker.
    registered = {'full_model_vectors.py','full_model_panel.py','full_model_diagnostic.py','full_model_cost.py'}
    files = sorted(p for p in (repo/'src/maxrl').rglob('*.py')
                   if not p.name.startswith('full_model_') or p.name in registered)
    files += [repo/name for name in ('scripts/modal_countdown.py', 'scripts/modal_full_model.py',
              'pyproject.toml', 'uv.lock', 'configs/pilot.json', 'configs/main.json')]
    required = {'full_model_panel.py', 'full_model_vectors.py', 'full_gradients.py', 'mechanism.py', 'model.py'}
    if not required <= {f.name for f in files}:
        raise RuntimeError('Required source files are missing')
    return {f.relative_to(repo).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def put_bytes(name, payload):
    with volume.batch_upload() as upload:
        for filename, data in payload.items():
            upload.put_file(io.BytesIO(data), str(Path(PREFIX)/name/filename))


def put_json(panel, filename, record):
    put_bytes(panel, {filename: json.dumps(record, allow_nan=False, indent=2).encode() + b'\n'})


def record(panel, name):
    try:
        return json.loads(b''.join(volume.read_file(f'{PREFIX}/{panel}/{name}')))
    except FileNotFoundError:
        return None


def metered():
    end = (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()
    raw = subprocess.check_output(['modal', 'billing', 'report', '--profile', 'acarmi', '--start',
                                   '2026-12-01', '--end', end, '--resolution', 'h',
                                   '--tag-names', 'study', '--json'], text=True)
    total = 0.
    for row in json.loads(raw):
        tags = row.get('tags') or {}
        if isinstance(tags, str):
            tags = json.loads(tags)
        if tags.get('study') == STUDY:
            total += number(row['cost'], 'metered cost')
    return total


def attempt_history():
    try:
        entries = volume.listdir(PREFIX, recursive=True)
    except FileNotFoundError:
        return {}
    keys = {Path(e.path).relative_to(PREFIX) for e in entries}
    if Path('budget-stop.json') in keys:
        raise RuntimeError('The full-model study reached its budget stop')
    attempts = {}
    for key in sorted(k for k in keys if k.name == 'reservation.json'):
        namespace = key.parent.as_posix()
        receipt = record(namespace, 'receipt.json')
        if receipt is None:
            raise RuntimeError(f'Unsettled or active reservation: {namespace}')
        if receipt['status'] not in ('complete', 'stopped'):
            raise RuntimeError(f'Unexpected attempt status in {namespace}')
        gate = receipt.get('projection') or {}
        if not gate and key.parent/'pilot.json' in keys:
            gate = (record(namespace, 'pilot.json') or {}).get('projection') or {}
        if receipt.get('budget_stop') or gate.get('proceed') is False:
            raise RuntimeError(f'Budget stop recorded in {namespace}')
        attempts[namespace] = receipt
    return attempts


def attempt_namespace(panel, attempt, diagnostic, history):
    if not re.fullmatch(r'[a-z][a-z0-9-]{0,39}', attempt):
        raise ValueError('Use a lowercase attempt name, up to 40 letters, digits and hyphens')
    if diagnostic and (panel != 'discovery' or attempt != 'rms-diagnostic'):
        raise ValueError('Use discovery --attempt rms-diagnostic for the one diagnostic')
    if (attempt == 'rms-diagnostic') != diagnostic:
        raise ValueError('The reserved diagnostic attempt requires --diagnostic')
    namespace = panel if attempt == 'initial' else f'{panel}/attempts/{attempt}'
    completed = [r for r in history.values() if r['panel'] == panel and
                 not r.get('diagnostic') and r['status'] == 'complete']
    if completed and namespace not in history:
        raise RuntimeError(f'{panel} is already complete')
    if attempt != 'initial' and not any(r['panel'] == panel and not r.get('diagnostic')
            and r['status'] == 'stopped' for r in history.values()):
        raise RuntimeError('Named attempts require a previously stopped scientific attempt')
    return namespace


def reserve(namespace, reservation, slot):
    # Both filenames are committed by one server-side VolumePutFiles call with
    # disallow_overwrite_existing_files. Concurrent claimants see the same next
    # slot and only one can obtain it, even if they chose different attempt names.
    data = json.dumps(reservation, allow_nan=False).encode()
    with volume.batch_upload() as upload:
        for name in (f'slots/{slot:04d}.json', f'{namespace}/reservation.json'):
            upload.put_file(io.BytesIO(data), f'{PREFIX}/{name}')


def published_discovery(receipt):
    rel = RESULT / 'discovery/summary.json'
    tip = subprocess.check_output(['git', 'ls-remote', 'origin', 'refs/heads/main'],
                                  cwd=REPO, text=True).split()
    if len(tip) != 2:
        raise RuntimeError('Missing origin/main for discovery publication check')
    blob = subprocess.check_output(['git', 'show', f'{tip[0]}:{rel}'], cwd=REPO)
    if hashlib.sha256(blob).hexdigest() != receipt['outputs']['summary.json']:
        raise RuntimeError('The discovery summary on origin/main differs from the completed worker')
    return tip[0]


def select_pack(folder, panel, diagnostic=False):
    names = {p.name for p in folder.iterdir()}
    required = {'diagnostic.json'} if diagnostic else PACK_FILES
    if names != required or any((folder/n).is_symlink() or not (folder/n).is_file() for n in names):
        raise ValueError(f'Expected only these regular input files: {sorted(required)}')
    if sum((folder/n).stat().st_size for n in names) > 512 * 1024**2:
        raise ValueError('Oversize panel pack')
    payload = {n: (folder/n).read_bytes() for n in sorted(names)}
    metadata = json.loads(payload['diagnostic.json' if diagnostic else 'pack.json'])
    if metadata['panel'] != panel or (diagnostic and not 1 <= len(metadata['records']) <= 3):
        raise ValueError('Packed data for a different panel')
    return payload


def run_step(phase, pack, scratch, output, deadline, cpu):
    remaining = deadline - time.time()
    if remaining <= 0:
        raise RuntimeError('Budget deadline reached')
    cmd = [str(matrix.REMOTE_REPO/'.venv/bin/python'), '-m', 'maxrl.full_model_panel',
           phase, '--pack', str(pack), '--scratch', str(scratch)]
    if phase == 'calibrate':
        pilot = json.loads((scratch/'pilot.json').read_bytes())
        occupied = min(32, math.ceil(1.15*max(pilot['n_nonempty']['candidate'])))
        cmd = [str(matrix.REMOTE_REPO/'.venv/bin/python'), '-m', 'maxrl.full_model_cost',
               '--occupied', str(occupied), '--out', str(output)]
    elif phase == 'diagnostic':
        cmd = [str(matrix.REMOTE_REPO/'.venv/bin/python'), '-m', 'maxrl.full_model_diagnostic',
               '--pack', str(pack), '--out', str(output)]
    elif phase == 'finish':
        cmd += ['--out', str(output)]
    threads = str(cpu)
    env = dict(os.environ, OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads,
               MKL_NUM_THREADS=threads, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONUNBUFFERED='1')
    env.pop('PYTHONPATH', None)
    subprocess.run(cmd, cwd=matrix.REMOTE_REPO, env=env, timeout=remaining, check=True)


@app.function(image=image, gpu='A10', cpu=(CPU, CPU), memory=(1024*MEMORY_GIB, 1024*MEMORY_GIB),
              startup_timeout=STARTUP, single_use_containers=True, max_containers=1, retries=0)
def run_panel(panel, payload, reservation):
    start = time.monotonic()
    started_utc = utc()
    call_id = modal.current_function_call_id()
    namespace = reservation.get('namespace', panel)
    diagnostic = reservation.get('diagnostic', False)
    # A preempted input can be redelivered even with application-level retries disabled.
    # Claim on the durable Volume before any gradient work.
    put_json(namespace, 'owner.json', dict(call_id=call_id, started_utc=started_utc))
    rate = reservation['hourly_usd']
    result = {**reservation, 'call_id':call_id, 'worker_started_utc':started_utc}
    try:
        gpu = matrix._gpu_name()
        result['gpu'] = gpu
        result['worker_region'] = os.environ.get('MODAL_REGION')
        result['worker_cloud'] = os.environ.get('MODAL_CLOUD_PROVIDER')
        required_gpu = reservation['required_gpu']
        if required_gpu != 'NVIDIA A10':
            raise ValueError('Unknown reserved GPU requirement')
        if gpu != required_gpu:
            result['hardware_stop'] = True
            raise RuntimeError(f'Got {gpu}; required {required_gpu}. Stopped before replay.')
        if hashes(payload) != reservation['input_sha256']:
            raise RuntimeError('Input fingerprint mismatch')
        if source_hashes(matrix.REMOTE_REPO) != reservation['source_sha256']:
            raise RuntimeError('Worker source differs from launch fingerprint')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result['free_local_ssd_bytes'] = shutil.disk_usage(root).free
            if not diagnostic and result['free_local_ssd_bytes'] < 160 * 1024**3:
                raise RuntimeError('Full-model check needs 160 GiB of free local SSD')
            pack, scratch, out = root/'pack', root/'scratch', root/'out'
            pack.mkdir()
            scratch.mkdir()
            for name, data in payload.items():
                (pack/name).write_bytes(data)
            if diagnostic:
                run_step('diagnostic', pack, scratch, out, reservation['deadline'], reservation['cpu'])
                if out.stat().st_size > 1024**2:
                    raise ValueError('Oversize diagnostic result')
                result.update(status='complete', diagnostic_result=json.loads(out.read_bytes()))
                return result
            run_step('pilot', pack, scratch, out, reservation['deadline'], reservation['cpu'])
            pilot = json.loads((scratch/'pilot.json').read_bytes())
            run_step('calibrate', pack, scratch, root/'calibration.json', reservation['deadline'], reservation['cpu'])
            pilot['calibration'] = json.loads((root/'calibration.json').read_bytes())
            wall = max(time.monotonic()-start, time.time()-reservation['submitted_epoch'])
            gate = projection(panel, pilot, wall, rate, reservation['prior_usd'],
                              reservation['memory_gib'], reservation['ram_gib_hourly_usd'])
            put_json(namespace, 'pilot.json', dict(timing=pilot, projection=gate, timestamp_utc=utc()))
            print(json.dumps({'panel': panel, 'projection': gate}), flush=True)
            if not gate['proceed']:
                result.update(budget_stop=True, projection=gate)
                raise RuntimeError(f'Measured full-model projection exceeds ${CAP:g}')
            run_step('finish', pack, scratch, out, reservation['deadline'], reservation['cpu'])
            paths = sorted(out.iterdir())
            if (not (out/'summary.json').is_file() or any(p.suffix not in {'.json', '.csv', '.md'}
                    or not p.is_file() or p.is_symlink() for p in paths)
                    or sum(p.stat().st_size for p in paths) > 16*1024**2):
                raise ValueError('Invalid panel report outputs')
            outputs = {p.name: p.read_bytes() for p in paths}
            if json.loads(outputs['summary.json'])['panel'] != panel:
                raise ValueError('Panel summary identity mismatch')
            put_bytes(f'{namespace}/outputs', outputs)
            result.update(status='complete', outputs=hashes(outputs), projection=gate)
    except BaseException as exc:
        result.update(status='stopped', error=f'{type(exc).__name__}: {exc}')
        if not diagnostic and (isinstance(exc, subprocess.TimeoutExpired) or time.time() >= reservation['deadline']):
            result['budget_stop'] = True
        raise
    finally:
        result['worker_seconds'] = time.monotonic() - start
        result['worker_usd'] = result['worker_seconds'] * rate / 3600
        result['worker_ended_utc'] = utc()
        wall = max(result['worker_seconds'], time.time()-reservation['submitted_epoch'])
        result['cost_upper_usd'] = (wall + TEARDOWN) * rate / 3600 + MARGIN_USD
        put_json(namespace, 'receipt.json', result)
    return result


def download(panel, receipt):
    dest = REPO/RESULT/panel
    dest.mkdir(parents=True, exist_ok=True)
    namespace = receipt.get('namespace', panel)
    compute = {**receipt, 'pilot': record(namespace, 'pilot.json')}
    if not compute['pilot'] or 'compute.json' in receipt['outputs']:
        raise ValueError('Invalid compute or output manifest')
    files = {'compute.json': json.dumps(compute, allow_nan=False, indent=2).encode() + b'\n'}
    for name, digest in receipt['outputs'].items():
        if Path(name).name != name:
            raise ValueError('Invalid report filename')
        raw = b''.join(volume.read_file(f'{PREFIX}/{namespace}/outputs/{name}'))
        if hashlib.sha256(raw).hexdigest() != digest:
            raise IOError(f'Panel output fingerprint mismatch: {name}')
        files[name] = raw
    for name, raw in files.items():
        path = dest/name
        if path.exists() and path.read_bytes() != raw:
            raise FileExistsError(f'An incompatible result exists: {name}')
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                staged = Path(tmp)/name
                staged.write_bytes(raw)
                os.link(staged, path)


def spawn_reserved(panel, payload, reservation):
    cpu = reservation['cpu']
    memory = reservation['memory_gib']*1024
    try:
        return run_panel.with_options(timeout=reservation['timeout_seconds'], gpu='A10',
                                      cpu=(cpu, cpu), memory=(memory, memory)).spawn(panel, payload, reservation)
    except modal.exception.InvalidError as exc:
        # The API explicitly rejected this request. A transport failure can leave
        # acceptance uncertain, so every other exception retains the pending slot.
        stopped = {**reservation, 'status':'stopped', 'error':f'Modal rejected the request: {exc}',
                   'call_id':None, 'worker_seconds':0., 'worker_usd':0., 'cost_upper_usd':0.,
                   'worker_ended_utc':None, 'rejected_utc':utc()}
        put_json(reservation['namespace'], 'receipt.json', stopped)
        raise


@app.local_entrypoint()
def main(panel: str, pack: str, attempt: str = 'initial', diagnostic: bool = False, compact: bool = False):
    if panel not in ('discovery', 'confirmation'):
        raise ValueError('Choose discovery or confirmation')
    if modal.Workspace.from_context().hydrate().name != 'acarmi':
        raise RuntimeError('This study requires the acarmi workspace')
    history = attempt_history()
    namespace = attempt_namespace(panel, attempt, diagnostic, history)
    existing = history.get(namespace)
    if existing is not None:
        if existing['status'] == 'complete':
            if not diagnostic:
                download(panel, existing)
            print(json.dumps(existing), flush=True)
            return
        raise RuntimeError(f"Attempt already stopped: {existing['error']}")
    publication = None
    if panel == 'confirmation':
        discovery = [r for r in history.values() if r['panel'] == 'discovery' and
                     not r.get('diagnostic') and r['status'] == 'complete']
        if len(discovery) != 1:
            raise RuntimeError('Complete discovery before opening confirmation')
        publication = published_discovery(discovery[0])
    payload = select_pack(Path(pack), panel, diagnostic)
    fingerprints = hashes(payload)
    if not diagnostic and any(r['input_sha256'] != fingerprints for r in history.values()
                              if r['panel'] == panel and not r.get('diagnostic')):
        raise ValueError('The scientific panel pack has changed between attempts')
    card = json.loads(subprocess.check_output(['modal','billing','rates','--profile','acarmi','--json']))
    cpu, memory = (COMPACT_CPU, COMPACT_RAM) if diagnostic or compact else (CPU, MEMORY_GIB)
    rate = hourly_rate(card, cpu, memory)
    attempts = {key: {k: r[k] for k in ('call_id', 'app_id', 'cost_upper_usd', 'worker_usd', 'status')}
                for key, r in history.items()}
    for key, r in history.items():
        if r.get('diagnostic_result') is not None:
            attempts[key]['diagnostic_result'] = r['diagnostic_result']
    prior = max(sum(number(r['cost_upper_usd'], 'attempt cost') for r in history.values()), metered())
    seconds = seconds_available(prior, rate, diagnostic)
    now = time.time()
    reservation = dict(panel=panel, namespace=namespace, diagnostic=diagnostic, gpu_request='A10', app_id=app.app_id,
                       required_gpu='NVIDIA A10', region=None, region_price_multiplier=1., cap_usd=CAP,
                       submitted_utc=utc(), submitted_epoch=now, deadline=now+seconds,
                       timeout_seconds=seconds, prior_usd=prior, prior_attempts=attempts, hourly_usd=rate,
                       cpu=cpu, memory_gib=memory, ram_gib_hourly_usd=number(card['mem_gib_hour_cost'], 'RAM rate'),
                       compact=bool(compact or diagnostic), input_sha256=fingerprints,
                       source_sha256=source_hashes(REPO),
                       git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
                       discovery_publication=publication)
    reserve(namespace, reservation, len(history)+1)
    call = spawn_reserved(panel, payload, reservation)
    print(json.dumps(dict(panel=panel, call_id=call.object_id, reservation=reservation)), flush=True)
    try:
        while True:
            try:
                receipt = call.get(timeout=min(60, max(0.1, reservation['deadline']-time.time())))
                break
            except TimeoutError:
                elapsed = time.time() - now
                spent = max(metered(), prior+elapsed*rate/3600)
                exceeded = spent + TEARDOWN*rate/3600 + MARGIN_USD >= CAP
                if time.time() >= reservation['deadline'] or exceeded:
                    if not diagnostic or exceeded:
                        put_bytes('', {'budget-stop.json': json.dumps(dict(namespace=namespace,
                                  timestamp_utc=utc(), accounted_usd=spent)).encode()})
                    raise RuntimeError('Cumulative full-model cost stop')
    except BaseException:
        call.cancel(terminate_containers=True)
        raise
    if not diagnostic:
        download(panel, receipt)
    print(json.dumps(receipt), flush=True)
