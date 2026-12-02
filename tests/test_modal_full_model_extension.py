"""Check extension scheduling with synthetic counts and empty publication history."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip('modal')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import modal_full_model_extension as ext


def test_extension_uses_actual_64_batch_input_counts_and_storage_pricing():
    card = dict(gpu_hour_cost_a10g=1.1,cpu_hour_cost=.0473,mem_gib_hour_cost=.008)
    pilot = dict(gradient_bytes=2_400_000_000,layout=[['mock',0,600_000_000]],n_nonempty={'candidate':[12]*8},
                 n_successes={'candidate':[20]*8,'reference':[30]*8},
                 phase_seconds=dict(candidate=15,reference=10,gram=3,accumulate=4,setup=9),
                 calibration=dict(tile_width=8192,fp64_tile_seconds={'cpu':.015,'cuda':.009},
                                  occupied=16,disk_read_bytes_per_second=4e8,disk_write_bytes_per_second=6e8))
    pack = dict(batches=list(range(64)),n_nonempty={'candidate':[14]*64},
                n_successes={'candidate':[24]*64,'reference':[20]*64})
    r = ext.layout_and_cost(pilot,pack,card,12,96)
    assert r['nonempty_cells']==64*14 and r['spool_bytes']==64*14*pilot['gradient_bytes']
    assert r['memory_gib'] >= r['disk_gib']/20
    assert r['hourly_usd'] == pytest.approx(1.1+12*.0473+r['memory_gib']*.008)
    assert r['gram_device']=='cuda' and r['parameter_slabs']==1
    expected_disk = math.ceil(((14+3)*pilot['gradient_bytes']+9*1024**3+r['spool_bytes'])/1024**3)
    assert r['disk_gib']==expected_disk
    comp = r['component_seconds_before_25pct_margin']
    assert 'accumulator' not in comp
    assert comp['batch_and_split_grams']==pytest.approx((64*(14+1)**2+4)/13**2*3)
    pack['n_nonempty']['candidate'] = [32]*64
    pack['n_successes']['candidate'] = [120]*64
    big = ext.layout_and_cost(pilot,pack,card,12,96)
    assert big['parameter_slabs']==2 and big['disk_gib']<=3072
    assert big['panel_projected_usd'] > r['panel_projected_usd']


def test_publication_check_precedes_read_of_extension_pack(monkeypatch):
    monkeypatch.setattr(ext.modal.Workspace,'from_context',
                        lambda:SimpleNamespace(hydrate=lambda:SimpleNamespace(name='acarmi')))
    monkeypatch.setattr(ext.registered,'attempt_history',lambda:{})
    monkeypatch.setattr(ext,'published',lambda *_: ext.completed({},'discovery'))
    monkeypatch.setattr(ext.registered,'select_pack',lambda *_:pytest.fail('premature pack read'))
    with pytest.raises(RuntimeError,match='completed registered'):
        ext.main('discovery','unused','initial',False)


def test_registered_and_64_batch_receipts_are_separate():
    records = {'discovery':{'panel':'discovery','status':'complete'},
               'extension/discovery':{'panel':'discovery','status':'complete','phase':'extension'}}
    assert ext.completed(records,'discovery') is records['discovery']
    assert ext.completed(records,'discovery',extension=True) is records['extension/discovery']
