"""Run the 64-batch extension on two or four co-located A10s, with shared local SSD.

MODAL_PROFILE=acarmi python -m scripts.modal_full_model_batches --panel discovery --pack DIR --devices 4
Use --plan-only after both registered panels and their figure have been published.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import tempfile
import time

import modal

from scripts import modal_full_model as registered
from scripts import modal_full_model_extension as extension
from scripts.modal_full_model_extension import actual_devices

BLOCK = 262144


def split_batches(seconds, devices):
    """Keep equal batch counts while distributing the predicted backward work."""
    if len(seconds)!=64 or devices not in (2,4):
        raise ValueError('Expected 64 batches and two or four local A10s')
    groups = [[] for _ in range(devices)]
    loads = [0.]*devices
    for b in sorted(range(64),key=lambda i:(-seconds[i],i)):
        lane = min((j for j in range(devices) if len(groups[j])<64//devices),key=lambda j:(loads[j],j))
        groups[lane].append(b)
        loads[lane] += seconds[b]
    return [sorted(g) for g in groups], loads


def split_coordinates(n, devices):
    blocks = math.ceil(n/BLOCK)
    bounds = [min(n,((j*blocks)//devices)*BLOCK) for j in range(devices)] + [n]
    if any(hi<=lo for lo,hi in zip(bounds,bounds[1:])):
        raise ValueError('Insufficient coordinate blocks for the chosen devices')
    return list(map(list,zip(bounds,bounds[1:])))


def estimate(plan, read_bps, write_bps):
    for v in (read_bps, write_bps):
        if not 0 < float(v) < math.inf:
            raise ValueError('Invalid concurrent SSD throughput')
    # The registered backward timings already include some local gradient-write
    # cost. Keeping all of that time and adding the complete measured map-store
    # write is conservative when the two workloads share buffers.
    write = plan['exchange_bytes']/write_bps
    read = plan['exchange_bytes']/read_bps
    map_seconds = plan['peak_lane_backward_seconds'] + write + plan['load_seconds']
    partial_seconds = plan['peak_lane_gram_seconds'] + read
    final_seconds = plan['cpu_reduce_seconds']
    wall = map_seconds+partial_seconds+final_seconds
    return dict(read_bps=read_bps,write_bps=write_bps,map_seconds=map_seconds,
                partial_seconds=partial_seconds,cpu_reduce_seconds=final_seconds,
                expected_pipeline_seconds=wall,expected_worker_usd=wall*plan['hourly_usd']/3600,
                # One cold start and teardown; every allocated GPU bills throughout every phase.
                projected_worker_usd=(1.25*wall + registered.STARTUP + registered.TEARDOWN + 60)
                                     *plan['hourly_usd']/3600+registered.MARGIN_USD)


def plan_cost(pilot, pack, card, base_cpu, base_memory, devices):
    # Reuse the serial estimator's input validation and record a comparable baseline.
    serial = extension.layout_and_cost(pilot,pack,card,base_cpu,base_memory)
    c,r,k = pack['n_successes']['candidate'],pack['n_successes']['reference'],pack['n_nonempty']['candidate']
    phase,cal = pilot['phase_seconds'],pilot['calibration']
    c0,r0,k0 = (pilot['n_successes']['candidate'][0],pilot['n_successes']['reference'][0],
                pilot['n_nonempty']['candidate'][0])
    # Up to eight physical CPU cores per local GPU. Include a conservative
    # adjustment for the lower per-lane CPU allocation versus the timed pilot.
    threads = min(base_cpu,8)
    cpu = devices*threads
    adjustment = max(1.,base_cpu/threads)
    work = [adjustment*(max(ns/c0,nk/k0)*phase['candidate'] + nr/r0*phase['reference'])
            for ns,nr,nk in zip(c,r,k)]
    groups,loads = split_batches(work,devices)
    vec = pilot['gradient_bytes']
    d = vec//4
    parity_vectors = sum(len({b%2 for b in group}) for group in groups)
    exchange = (sum(k)+parity_vectors)*vec
    # Maps stream each gradient directly into its final row blocks. Keep extra
    # space for the input pack, output, filesystem metadata and reference helpers.
    disk_gib = max(512,math.ceil((exchange+16*1024**3)/1024**3))
    if disk_gib>3072:
        raise ValueError('Complete batch maps exceed the 3-TiB local SSD limit')
    memory = max(base_memory,devices*16,math.ceil(disk_gib/20))
    rate = registered.hourly_rate(card,cpu,memory)+(devices-1)*float(card['gpu_hour_cost_a10g'])
    # Per-coordinate products in the calibrated kernel: puzzle mixing plus each
    # method's 64x64 Gram. Add the integrated candidate Grams and target dots.
    bench_ops = 64*25*cal['occupied'] + 25*64**2
    ops = 64*25*max(k) + 25*64**2 + sum((nk+1)**2 for nk in k)
    cuts = split_coordinates(d,devices)
    largest_tiles = max(sum(math.ceil((min(b,hi)-max(a,lo))/cal['tile_width'])
                            for _,a,b in pilot['layout'] if min(b,hi)>max(a,lo)) for lo,hi in cuts)
    peak_gram = largest_tiles*cal['fp64_tile_seconds']['cuda']*max(1.,ops/bench_ops)
    plan = dict(devices=devices,cpu=cpu,threads_per_lane=threads,memory_gib=memory,disk_gib=disk_gib,
                hourly_usd=rate,batch_groups=groups,coordinate_ranges=cuts,exchange_bytes=exchange,
                peak_lane_backward_seconds=max(loads),peak_lane_gram_seconds=peak_gram,
                load_seconds=phase['setup']*adjustment,cpu_reduce_seconds=45.,
                serial_projected_usd=serial['panel_projected_usd'])
    # Single-device calibration informs the prelaunch estimate without assuming
    # linear bandwidth scaling across lanes; replace it with a concurrent test
    # on the assigned scratch disk before opening the maps.
    initial = estimate(plan,cal['disk_read_bytes_per_second'],cal['disk_write_bytes_per_second'])
    plan.update(prelaunch_estimate=initial,panel_projected_usd=initial['projected_worker_usd'])
    return plan


def sources(repo):
    out = extension.sources(repo)
    new = [repo/name for name in ('scripts/modal_full_model_batches.py', 'src/maxrl/full_model_extension_tiles.py',
                                  'src/maxrl/full_model_parallel_cost.py')]
    return {**out,**{p.relative_to(repo).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in new}}


def lane_env(device, threads):
    val = str(threads)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),OMP_NUM_THREADS=val,MKL_NUM_THREADS=val,
               OPENBLAS_NUM_THREADS=val,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1')
    env.pop('PYTHONPATH',None)
    return env


def run_wave(commands, envs, deadline, repo):
    """Abort every sibling promptly on an error or the shared spend deadline."""
    if len(commands)!=len(envs):
        raise ValueError('Each process requires an explicit device assignment')
    children = []
    try:
        for cmd,env in zip(commands,envs):
            children.append(subprocess.Popen(cmd,env=env,cwd=repo,start_new_session=True))
        while True:
            statuses = [p.poll() for p in children]
            if any(code not in (0,None) for code in statuses):
                raise RuntimeError(f'Extension subprocess failed: {statuses}')
            if all(code==0 for code in statuses):
                return
            if time.time() >= deadline:
                raise TimeoutError('Full-model allocation deadline reached')
            time.sleep(.3)
    finally:
        for child in children:
            if child.poll() is None:
                try:
                    os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for child in children:
            child.wait()


def cost_gate(reservation, forecast, remaining_seconds, elapsed):
    rate = reservation['hourly_usd']
    projected = (reservation['prior_usd']+reservation['confirmation_proxy_usd']+registered.MARGIN_USD
                 +(elapsed+1.25*remaining_seconds+registered.TEARDOWN)*rate/3600)
    return dict(projected_usd=projected,proceed=projected<=registered.CAP,elapsed_seconds=elapsed,
                estimated_remaining_seconds=remaining_seconds,forecast=forecast,cap_usd=registered.CAP)


def worker(payload, reservation):
    ns = reservation['namespace']
    started = time.monotonic()
    call_id = modal.current_function_call_id()
    result = {**reservation,'call_id':call_id,'worker_started_utc':registered.utc()}
    registered.put_json(ns,'owner.json',dict(call_id=call_id,started_utc=result['worker_started_utc']))
    plan = reservation['plan']
    rate = plan['hourly_usd']
    try:
        repo = registered.matrix.REMOTE_REPO
        result['worker_cloud'] = os.environ.get('MODAL_CLOUD_PROVIDER')
        result['worker_region'] = os.environ.get('MODAL_REGION')
        cards = actual_devices(plan['devices'])
        result['gpu_devices'] = cards
        result['gpus'] = [c['name'] for c in cards]
        gpus = [c['uuid'] for c in cards]
        if registered.hashes(payload)!=reservation['input_sha256'] or sources(repo)!=reservation['source_sha256']:
            raise RuntimeError('Extension inputs or source differ from reservation')
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            free = min(shutil.disk_usage(work).free,plan['disk_gib']*1024**3)
            if free < plan['exchange_bytes']+8*1024**3:
                raise RuntimeError('Insufficient actual SSD space for the complete disjoint batch maps')
            result['free_ssd_bytes'] = free
            pack = work/'pack'
            pack.mkdir()
            for name,raw in payload.items():
                (pack/name).write_bytes(raw)
            py = str(repo/'.venv/bin/python')
            module = [py,'-m','maxrl.full_model_extension']
            deadline = reservation['deadline']
            envs = [lane_env(g,plan['threads_per_lane']) for g in gpus]
            bench = work/'parallel-cost.json'
            run_wave([[py,'-m','maxrl.full_model_parallel_cost','--directory',str(work),'--out',str(bench),
                       '--lanes',str(len(gpus))]],[lane_env('',plan['cpu'])],min(deadline,time.time()+120),repo)
            measurements = json.loads(bench.read_bytes())
            result['parallel_calibration'] = measurements
            forecast = estimate(plan,measurements['aggregate_read_bytes_per_second'],
                                measurements['aggregate_write_bytes_per_second'])
            def gate(label,remaining):
                elapsed=max(time.monotonic()-started,time.time()-reservation['submitted_epoch'])
                g = cost_gate(reservation,forecast,remaining,elapsed)
                registered.put_json(ns,label+'.json',g)
                result['projection']=g
                print(json.dumps({label:g}),flush=True)
                if not g['proceed']:
                    result['budget_stop']=True
                    raise RuntimeError('Measured full-model projection exceeds $50')
            gate('before-maps',forecast['expected_pipeline_seconds'])
            maps = [work/f'map-{j}' for j in range(len(gpus))]
            commands = []
            for j,batches in enumerate(plan['batch_groups']):
                scratch=work/f'scratch-{j}'
                scratch.mkdir()
                commands.append([*module,'map','--pack',str(pack),'--scratch',str(scratch),
                                 '--out',str(maps[j]),'--batches',','.join(map(str,batches)),
                                 '--disk-limit-mib',str(1024*plan['disk_gib'])])
            phase_start=time.monotonic()
            run_wave(commands,envs,deadline,repo)
            result['map_seconds']=time.monotonic()-phase_start
            gate('before-partials',forecast['partial_seconds']+forecast['cpu_reduce_seconds'])
            partials=[work/f'partial-{j}' for j in range(len(gpus))]
            map_args=[arg for p in maps for arg in ('--maps',str(p))]
            commands = [[*module,'partial','--pack',str(pack),*map_args,'--lo',str(lo),'--hi',str(hi),
                         '--device','cuda','--out',str(partials[j])] for j,(lo,hi) in enumerate(plan['coordinate_ranges'])]
            phase_start=time.monotonic()
            run_wave(commands,envs,deadline,repo)
            result['partial_seconds']=time.monotonic()-phase_start
            args=[arg for p in partials for arg in ('--partial',str(p))]
            out=work/'summary'
            phase_start=time.monotonic()
            run_wave([[*module,'reduce','--pack',str(pack),*args,'--out',str(out)]],
                     [lane_env('',plan['cpu'])],deadline,repo)
            result['cpu_reduce_seconds']=time.monotonic()-phase_start
            raw=(out/'summary.json').read_bytes()
            summary=json.loads(raw)
            if len(raw)>32*1024**2 or summary['panel']!=reservation['panel'] or summary['batches']!=list(range(64)):
                raise ValueError('Unexpected reduced extension output')
            registered.put_bytes(f'{ns}/outputs',{'summary.json':raw})
            result.update(status='complete',outputs=registered.hashes({'summary.json':raw}))
    except BaseException as e:
        result.update(status='stopped',error=f'{type(e).__name__}: {e}')
        if time.time()>=reservation['deadline']:
            result['budget_stop']=True
        raise
    finally:
        result['worker_seconds']=time.monotonic()-started
        result['worker_usd']=result['worker_seconds']*rate/3600
        result['worker_ended_utc']=registered.utc()
        wall=max(result['worker_seconds'],time.time()-reservation['submitted_epoch'])
        result['cost_upper_usd']=(wall+registered.TEARDOWN)*rate/3600+registered.MARGIN_USD
        registered.put_json(ns,'receipt.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',choices=('discovery','confirmation'),required=True)
    parser.add_argument('--pack',required=True)
    parser.add_argument('--devices',type=int,choices=(2,4),default=4)
    parser.add_argument('--region',choices=('eu','eu-west'),default=None,
                        help='Optional Broad EU (1.15x) or EU West (1.75x); default is unpinned')
    parser.add_argument('--attempt',default='initial')
    parser.add_argument('--plan-only',action='store_true')
    a=parser.parse_args()
    extension.main(a.panel,a.pack,a.attempt,False,devices=a.devices,plan_only=a.plan_only,region=a.region)
