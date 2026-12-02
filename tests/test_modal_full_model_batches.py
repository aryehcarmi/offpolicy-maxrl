"""CPU-only coverage for single-host A10 batch ownership, spend and reduction."""
import json
from pathlib import Path
import sys
import time

import pytest

pytest.importorskip('modal')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import modal_full_model_batches as batch


def inputs():
    c=[8+(b*13)%77 for b in range(64)]
    k=[max(1,min(n,1+(b*17)%27)) for b,n in enumerate(c)]
    meta=dict(batches=list(range(64)),n_nonempty={'candidate':k},
              n_successes={'candidate':c,'reference':[n+6 for n in c]})
    pilot=dict(gradient_bytes=2400000000,layout=[['mock',0,600000000]],n_nonempty={'candidate':k[:8]},
               n_successes={'candidate':c[:8],'reference':[n+6 for n in c[:8]]},
               phase_seconds=dict(candidate=10,reference=8,gram=3,accumulate=15,setup=5),
               calibration=dict(fp64_tile_seconds={'cuda':.02,'cpu':.04},tile_width=8192,
                                occupied=22,disk_read_bytes_per_second=5e9,disk_write_bytes_per_second=4e9))
    card=dict(gpu_hour_cost_a10g=1.1,mem_gib_hour_cost=.008,cpu_hour_cost=.0473)
    return meta,pilot,card


@pytest.mark.parametrize('devices',[2,4])
def test_local_plan_has_disjoint_batches_and_no_bulk_exchange(devices):
    meta,pilot,card=inputs()
    p=batch.plan_cost(pilot,meta,card,12,96,devices)
    assert sorted(sum(p['batch_groups'],[]))==list(range(64))
    assert [len(group) for group in p['batch_groups']]==[64//devices]*devices
    assert p['coordinate_ranges'][0][0]==0 and p['coordinate_ranges'][-1][-1]==600000000
    assert all(a[1]==b[0] and a[1]%batch.BLOCK==0 for a,b in zip(p['coordinate_ranges'],p['coordinate_ranges'][1:]))
    assert p['disk_gib']*1024**3>=p['exchange_bytes']+16*1024**3
    assert p['hourly_usd']==pytest.approx(devices*1.1+p['cpu']*.0473+p['memory_gib']*.008)
    assert p['panel_projected_usd']>p['prelaunch_estimate']['expected_worker_usd']


@pytest.mark.parametrize('slow',[False,True])
def test_worker_rechecks_assigned_disk_then_maps_each_batch_once(monkeypatch,slow):
    meta,pilot,card=inputs()
    p=batch.plan_cost(pilot,meta,card,12,96,4)
    records,steps=[],[]
    monkeypatch.setattr(batch, 'actual_devices',lambda n:[dict(name=('NVIDIA A10','NVIDIA A10G')[i%2],uuid=f'GPU-{i}') for i in range(n)])
    monkeypatch.setattr(batch,'sources',lambda _: {})
    monkeypatch.setattr(batch.registered,'put_json',lambda ns,n,data:records.append((n,data.copy())))
    monkeypatch.setattr(batch.registered,'put_bytes',lambda *a:None)
    from types import SimpleNamespace
    monkeypatch.setattr(batch.shutil,'disk_usage',lambda _:SimpleNamespace(free=3*1024**4))
    def wave(cmds,envs,deadline,repo):
        steps.append((cmds,envs))
        cmd=cmds[0]
        if 'maxrl.full_model_parallel_cost' in cmd:
            speed=10000 if slow else 1e9
            Path(cmd[cmd.index('--out')+1]).write_text(json.dumps(dict(aggregate_read_bytes_per_second=speed,
                                                                     aggregate_write_bytes_per_second=speed)))
        elif 'reduce' in cmd:
            out=Path(cmd[cmd.index('--out')+1])
            out.mkdir()
            (out/'summary.json').write_text(json.dumps(dict(panel='discovery',batches=list(range(64)))))
    monkeypatch.setattr(batch,'run_wave',wave)
    payload={'pack.json':b'{}'}
    r=dict(namespace='extension/discovery',plan=p,panel='discovery',deadline=time.time()+3600,
           hourly_usd=p['hourly_usd'],prior_usd=3.,confirmation_proxy_usd=4.,input_sha256=batch.registered.hashes(payload),
           source_sha256={},submitted_epoch=time.time())
    if slow:
        with pytest.raises(RuntimeError,match='exceeds'):
            batch.worker(payload,r)
        assert len(steps)==1 and records[-1][1]['budget_stop']
    else:
        result=batch.worker(payload,r)
        assert result['status']=='complete'
        assert result['gpus']==['NVIDIA A10','NVIDIA A10G']*2
        assert [c['uuid'] for c in result['gpu_devices']]==[f'GPU-{i}' for i in range(4)]
        assert [len(commands) for commands,envs in steps]==[1,4,4,1]
        seen=[]
        for cmd,env in zip(*steps[1]):
            seen.extend(map(int,cmd[cmd.index('--batches')+1].split(',')))
            assert 'map' in cmd and env['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
        assert sorted(seen)==list(range(64))
        assert steps[-1][1][0]['CUDA_VISIBLE_DEVICES']==''


@pytest.mark.parametrize('region,factor',[(None,1.),('eu',1.15),('eu-west',1.75)])
def test_region_prices_entire_parallel_machine(region,factor):
    meta,pilot,card=inputs()
    prices,actual=batch.extension.regional_rates(card,region)
    base=batch.plan_cost(pilot,meta,card,12,96,4)
    plan=batch.plan_cost(pilot,meta,prices,12,96,4)
    assert actual==factor and plan['hourly_usd']==pytest.approx(base['hourly_usd']*factor)


@pytest.mark.parametrize('raw,ok', [
    ('NVIDIA A10G, GPU-a\nNVIDIA A10G, GPU-b',True),
    ('NVIDIA A10, GPU-a\nNVIDIA A10G, GPU-b',True),
    ('NVIDIA A10, GPU-a\nNVIDIA A10, GPU-a',False),
    ('NVIDIA A100, GPU-a\nNVIDIA A10G, GPU-b',False),
    ('NVIDIA A10, GPU-a\nNVIDIA A10G, ',False),
    ('NVIDIA A10G, GPU-a',False),
])
def test_hardware_identity(monkeypatch,raw,ok):
    monkeypatch.setattr(batch.subprocess,'check_output',lambda *a,**k:raw)
    if ok:
        assert batch.actual_devices(2) == [dict(name=s.split(', ')[0],uuid=s.split(', ')[1]) for s in raw.splitlines()]
    else:
        with pytest.raises(RuntimeError):
            batch.actual_devices(2)
