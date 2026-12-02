"""Run the 64-batch extension after publication of both registered panels and their figure.

MODAL_PROFILE=acarmi python -m scripts.modal_full_model_extension --panel discovery --pack /path/to/pack
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import modal

from scripts import modal_full_model as registered


def completed(history, panel, *, extension=False):
    matching = [r for ns,r in history.items() if ns.startswith('extension/') == extension and
                r['panel'] == panel and not r.get('diagnostic') and r['status'] == 'complete']
    if len(matching) != 1:
        raise RuntimeError(f'Expected exactly one completed {"extension" if extension else "registered"} {panel} result')
    return matching[0]


def published(history, panel):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=registered.REPO)
    tip = git('ls-remote','origin','refs/heads/main').decode().split()[0]
    records = {}
    for phase in ('discovery','confirmation'):
        r = completed(history,phase)
        path = registered.RESULT/phase
        raw = git('show',f'{tip}:{path}/summary.json')
        if hashlib.sha256(raw).hexdigest() != r['outputs']['summary.json']:
            raise RuntimeError(f'Published registered {phase} summary differs from worker')
        git('cat-file','-e',f'{tip}:{path}/README.md')
        records[phase] = r
    for ext in ('png','pdf'):
        git('cat-file','-e',f'{tip}:results/poster/full-model-check.{ext}')
    if panel == 'confirmation':
        disc = completed(history,'discovery',extension=True)
        raw = git('show',f'{tip}:{registered.RESULT}/extension/discovery/summary.json')
        if hashlib.sha256(raw).hexdigest() != disc['outputs']['summary.json']:
            raise RuntimeError('Publish the completed extension discovery summary first')
    return tip,records


def layout_and_cost(pilot, pack, card, cpu, base_memory):
    """Use the actual 64 batch counts and registered timings on this panel."""
    c = pack['n_successes']['candidate']
    r = pack['n_successes']['reference']
    k = pack['n_nonempty']['candidate']
    if any(len(v) != 64 or any(type(n) is not int or n<0 or n>maximum for n in v)
           for v,maximum in [(c,256),(r,256),(k,32)]) or pack['batches'] != list(range(64)):
        raise ValueError('Expect all 64 batches and valid success and nonempty counts')
    phases = pilot['phase_seconds']
    cal = pilot['calibration']
    vec = pilot['gradient_bytes']
    c0 = pilot['n_successes']['candidate'][0]
    r0 = pilot['n_successes']['reference'][0]
    k0 = pilot['n_nonempty']['candidate'][0]
    spool = sum(k)*vec
    # Mirror full_model_extension.storage_slabs: one live candidate batch, three
    # reference/work vectors, 8 GiB spare. An extra GiB covers the <=512 MiB
    # input pack plus metadata while these files share the SSD.
    headroom = (max(k)+3)*vec + 9*1024**3
    max_disk = 3*1024**4
    d = vec//4
    cells = sum(k)
    max_width = (max_disk-headroom)//(4*cells) if cells else d
    slabs = max(1,math.ceil(d/max_width))
    slab_bytes = 4*cells*math.ceil(d/slabs)
    disk_gib = max(512,math.ceil((headroom+slab_bytes)/1024**3))
    memory = max(base_memory, math.ceil(disk_gib/20))
    rate = registered.hourly_rate(card,cpu,memory)
    best = min(cal['fp64_tile_seconds'],key=cal['fp64_tile_seconds'].get)
    tiles = sum(math.ceil((hi-lo)/cal['tile_width']) for _,lo,hi in pilot['layout']) + slabs - 1
    cross = tiles*cal['fp64_tile_seconds'][best]*max(1,max(k)/cal['occupied'])
    read = min(cal['disk_read_bytes_per_second'], .5*1024**3)
    write = min(cal['disk_write_bytes_per_second'], .5*1024**3)
    comp = dict(candidate=slabs*sum(max(ns/c0, nk/k0) for ns,nk in zip(c,k))*phases['candidate'],
                reference=sum(r)/r0*phases['reference'],
                batch_and_split_grams=(sum((1+nk)**2 for nk in k)+2**2)/(1+k0)**2*phases['gram'],
                reference_half_combine=vec*(2/read+1/write), cross_batch_gram=cross,
                spool_io=spool*(2/read+1/write), startup_finish=registered.STARTUP+phases['setup']+registered.TEARDOWN)
    estimated = 1.25*sum(comp.values())*rate/3600+registered.MARGIN_USD
    if not math.isfinite(estimated) or min(comp.values()) < 0:
        raise ValueError('Incomplete extension cost forecast')
    return dict(nonempty_cells=sum(k),successes=dict(candidate=sum(c),reference=sum(r)),spool_bytes=spool,
                cpu=cpu,memory_gib=memory,disk_gib=disk_gib,parameter_slabs=slabs,gram_device=best,
                hourly_usd=rate,component_seconds_before_25pct_margin=comp,panel_projected_usd=estimated)


def sources(repo):
    out = registered.source_hashes(repo)
    for p in ('src/maxrl/full_model_extension.py','src/maxrl/full_model_bootstrap.py',
              'scripts/modal_full_model_extension.py'):
        out[p] = hashlib.sha256((repo/p).read_bytes()).hexdigest()
    return out


def actual_devices(count):
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader,nounits'],text=True)
    cards = []
    for line in raw.strip().splitlines():
        name,uuid = (s.strip() for s in line.split(',',1))
        cards.append(dict(name=name,uuid=uuid))
    if (len(cards) != count or any(c['name'] not in ('NVIDIA A10','NVIDIA A10G') or
            not c['uuid'].startswith('GPU-') or len(c['uuid']) <= 4 for c in cards)
            or len({c['uuid'] for c in cards}) != count):
        raise RuntimeError(f'Expected {count} distinct NVIDIA A10 or A10G devices, found {cards}')
    return cards


def worker(payload, reservation):
    ns = reservation['namespace']
    start = time.monotonic()
    call_id = modal.current_function_call_id()
    r = {**reservation,'worker_started_utc':registered.utc(),'call_id':call_id}
    registered.put_json(ns,'owner.json',dict(call_id=call_id,started_utc=r['worker_started_utc']))
    plan = r['plan']
    try:
        repo = registered.matrix.REMOTE_REPO
        r['worker_region'] = os.environ.get('MODAL_REGION')
        r['worker_cloud'] = os.environ.get('MODAL_CLOUD_PROVIDER')
        r['gpu_devices'] = actual_devices(1)
        r['gpu'] = r['gpu_devices'][0]['name']
        if registered.hashes(payload) != r['input_sha256'] or sources(repo) != r['source_sha256']:
            raise RuntimeError('Extension source or inputs differ from reservation')
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            r['free_ssd_bytes'] = shutil.disk_usage(work).free
            pack,scratch,output = work/'pack',work/'scratch',work/'out'
            pack.mkdir()
            scratch.mkdir()
            for name,raw in payload.items():
                (pack/name).write_bytes(raw)
            env = dict(os.environ,OPENBLAS_NUM_THREADS=str(plan['cpu']),OMP_NUM_THREADS=str(plan['cpu']),
                       MKL_NUM_THREADS=str(plan['cpu']),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            env.pop('PYTHONPATH',None)
            command = [str(repo/'.venv/bin/python'), '-m','maxrl.full_model_extension','run','--pack',str(pack),
                       '--scratch',str(scratch),'--out',str(output),'--device',plan['gram_device'],
                       '--disk-limit-mib',str(1024*plan['disk_gib']),
                       '--max-candidate-passes',str(plan['parameter_slabs'])]
            subprocess.run(command,cwd=repo,env=env,timeout=max(.001,r['deadline']-time.time()),check=True)
            raw = (output/'summary.json').read_bytes()
            summary = json.loads(raw)
            if len(raw)>32*1024**2 or summary['panel']!=r['panel'] or summary['batches']!=list(range(64)):
                raise ValueError('Unexpected extension output')
            registered.put_bytes(f'{ns}/outputs', {'summary.json':raw})
            r.update(status='complete',outputs=registered.hashes({'summary.json':raw}))
    except BaseException as exc:
        r.update(status='stopped',error=f'{type(exc).__name__}: {exc}')
        if isinstance(exc,subprocess.TimeoutExpired) or time.time() >= r['deadline']:
            r['budget_stop'] = True
        raise
    finally:
        r['worker_seconds'] = time.monotonic()-start
        r['worker_usd'] = r['worker_seconds']*plan['hourly_usd']/3600
        r['worker_ended_utc'] = registered.utc()
        elapsed = max(r['worker_seconds'],time.time()-r['submitted_epoch'])
        r['cost_upper_usd'] = (elapsed+registered.TEARDOWN)*plan['hourly_usd']/3600+registered.MARGIN_USD
        registered.put_json(ns,'receipt.json',r)
    return r


def download(receipt):
    dest = registered.REPO/registered.RESULT/'extension'/receipt['panel']
    raw = b''.join(registered.volume.read_file(f"{registered.PREFIX}/{receipt['namespace']}/outputs/summary.json"))
    if hashlib.sha256(raw).hexdigest() != receipt['outputs']['summary.json']:
        raise IOError('Downloaded extension summary differs from worker')
    dest.mkdir(parents=True,exist_ok=True)
    for name,data in {'summary.json':raw,'compute.json':json.dumps(receipt,indent=2,allow_nan=False).encode()+b'\n'}.items():
        if (dest/name).exists():
            if (dest/name).read_bytes() != data:
                raise FileExistsError(dest/name)
            continue
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            staged = Path(tmp)/name
            staged.write_bytes(data)
            os.link(staged,dest/name)


def regional_rates(card,region):
    multipliers = {None:1., 'eu':1.15, 'eu-west':1.75}
    if region not in multipliers:
        raise ValueError('Choose a supported EU region or standard placement')
    factor = multipliers[region]
    return {key:float(card[key])*factor for key in ('gpu_hour_cost_a10g','cpu_hour_cost','mem_gib_hour_cost')},factor


def main(panel,pack_dir,attempt,check_only, *, devices=1, plan_only=False, region=None):
    if devices == 1:
        planner, execute, fingerprints_for_code = layout_and_cost, worker, sources
    else:
        from scripts import modal_full_model_batches as batch
        def planner(measured, meta, card, cpu, memory):
            return batch.plan_cost(measured, meta, card, cpu, memory, devices)
        execute, fingerprints_for_code = batch.worker, batch.sources
    if modal.Workspace.from_context().hydrate().name != 'acarmi':
        raise RuntimeError('Expected acarmi')
    history = registered.attempt_history()
    tip,registered_records = published(history,panel)
    if check_only:
        print(json.dumps(dict(published_at=tip,panel=panel)))
        return
    extension_history = {n.removeprefix('extension/'):r for n,r in history.items() if n.startswith('extension/')}
    ns = 'extension/'+registered.attempt_namespace(panel,attempt,False,extension_history)
    existing = history.get(ns)
    if existing:
        if existing['status'] == 'complete':
            download(existing)
            return
        raise RuntimeError(f"Extension attempt stopped: {existing['error']}")
    payload = registered.select_pack(Path(pack_dir),panel)
    fingerprints = registered.hashes(payload)
    for r in extension_history.values():
        if r['panel']==panel and r['input_sha256']!=fingerprints:
            raise ValueError('Extension inputs changed between attempts')
    card = json.loads(subprocess.check_output(['modal','billing','rates','--profile','acarmi','--json']))
    card,multiplier = regional_rates(card,region)
    source = registered_records[panel]
    pilot = registered.record(source.get('namespace',panel),'pilot.json')['timing']
    plan = planner(pilot,json.loads(payload['pack.json']),card,source['cpu'],source['memory_gib'])
    prior = max(sum(registered.number(r['cost_upper_usd'],'attempt cost') for r in history.values()),registered.metered())
    # Both registered panels are available. Until extension discovery is published,
    # charge the unopened confirmation extension its own registered pilot's projection.
    other = 0.
    if panel=='discovery':
        cf = registered_records['confirmation']
        cf_pilot = registered.record(cf.get('namespace','confirmation'),'pilot.json')['timing']
        proxy = {'batches':list(range(64))}
        for name,limit in [('n_successes',256),('n_nonempty',32)]:
            proxy[name] = {pool: [min(limit,math.ceil(1.15*n)) for n in counts]*8
                           for pool,counts in cf_pilot[name].items()}
        other = planner(cf_pilot,proxy,card,cf['cpu'],cf['memory_gib'])['panel_projected_usd']
    projected = prior + plan['panel_projected_usd'] + other
    if plan_only:
        print(json.dumps(dict(panel=panel,prior_usd=prior,plan=plan,confirmation_proxy_usd=other,projected_usd=projected)))
        return
    if projected > registered.CAP:
        registered.put_bytes('',{'budget-stop.json':json.dumps(dict(panel=panel,phase='extension',
                        projected_usd=projected,prior_usd=prior,plan=plan,timestamp_utc=registered.utc())).encode()})
        raise RuntimeError(f'Whole-study projection of ${projected:.2f} exceeds ${registered.CAP:g}')
    app = modal.App('countdown-column2-full-model-extension',tags={'study':registered.STUDY})
    rate = plan['hourly_usd']
    timeout = registered.seconds_available(prior + other,rate)
    gpu = 'A10' if devices==1 else f'A10:{devices}'
    func = app.function(image=registered.image,gpu=gpu,region=region,cpu=(plan['cpu'],plan['cpu']),
                        memory=(1024*plan['memory_gib'],1024*plan['memory_gib']),
                        ephemeral_disk=1024*plan['disk_gib'],timeout=timeout,startup_timeout=registered.STARTUP,
                        single_use_containers=True,max_containers=1,retries=0)(execute)
    with modal.enable_output(),app.run():
        now = time.time()
        reservation = dict(panel=panel,namespace=ns,phase='extension',app_id=app.app_id,registered_publication=tip,
                           submitted_epoch=now,submitted_utc=registered.utc(),deadline=now+timeout,
                           timeout_seconds=timeout,prior_usd=prior,hourly_usd=rate,cap_usd=registered.CAP,
                           input_sha256=fingerprints,source_sha256=fingerprints_for_code(registered.REPO),plan=plan,
                           devices=devices,gpu_request=gpu,region=region,region_price_multiplier=multiplier,
                           worker_reserved_usd=(timeout+registered.STARTUP+registered.TEARDOWN)*rate/3600
                               +registered.MARGIN_USD,
                           confirmation_proxy_usd=other,projected_usd=projected,
                           prior_attempts={n:r['cost_upper_usd'] for n,r in history.items()})
        registered.reserve(ns,reservation,len(history)+1)
        try:
            call = func.spawn(payload,reservation)
        except modal.exception.InvalidError as exc:
            registered.put_json(ns,'receipt.json',dict(**reservation,status='stopped',error=str(exc),
                                                       call_id=None,worker_seconds=0,worker_usd=0,cost_upper_usd=0))
            raise
        print(json.dumps(dict(call_id=call.object_id,reservation=reservation)),flush=True)
        try:
            while True:
                try:
                    receipt = call.get(timeout=min(60,max(.1,reservation['deadline']-time.time())))
                    break
                except TimeoutError:
                    spent = max(registered.metered(),prior+(time.time()-now)*rate/3600)
                    if time.time()>=reservation['deadline'] or spent+registered.TEARDOWN*rate/3600+registered.MARGIN_USD>=registered.CAP:
                        registered.put_bytes('',{'budget-stop.json':json.dumps(dict(namespace=ns,accounted_usd=spent,
                                                                                   timestamp_utc=registered.utc())).encode()})
                        raise RuntimeError('Full-model cost stop')
        except BaseException:
            call.cancel(terminate_containers=True)
            raise
        download(receipt)
        print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    from scripts.modal_full_model_extension import main as run
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',choices=('discovery','confirmation'),required=True)
    parser.add_argument('--attempt',default='initial')
    parser.add_argument('--pack')
    parser.add_argument('--check-publication',action='store_true')
    args=parser.parse_args()
    if not args.check_publication and not args.pack:
        parser.error('--pack is required to launch')
    run(args.panel,args.pack,args.attempt,args.check_publication)
