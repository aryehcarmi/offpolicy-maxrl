"""Fallback gate, original-shard identity and cumulative budget on CPU."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip('modal')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import modal_count_trajectory as fallback


def report():
    return dict(trajectory='fresh', panel='discovery', target_checkpoint_id=fallback.FRESH_TARGET,
                max_abs_self_log_weight=.01, selected_lag=None,
                lags=[dict(lag=v,drift_pass=False,overlap_pass=True) for v in (1,4,16,64)])


def test_gate_requires_complete_committed_no_lag_decision():
    data = report()
    fallback.check_selection(data)
    data['lags'][-1]['drift_pass'] = True
    with pytest.raises(ValueError,match='passing Fresh'):
        fallback.check_selection(data)
    data = report()
    data['selected_lag'] = 1
    with pytest.raises(ValueError,match='passing Fresh'):
        fallback.check_selection(data)
    data = report()
    data['lags'][0]['lag'] = 4
    with pytest.raises(ValueError,match='distinct'):
        fallback.check_selection(data)
    data = report()
    data['max_abs_self_log_weight'] = .0100001
    with pytest.raises(ValueError,match='self-rescore'):
        fallback.check_selection(data)


def test_budget_includes_both_accounts_and_reserved_worker_time():
    used, reserved = fallback.wave_budget(11., 12., 2., 1., 4, 1.3226, 3600)
    assert used == 14.
    assert reserved > 4*1.3226
    with pytest.raises(RuntimeError,match='spending stop'):
        fallback.wave_budget(11.,12.,185.,180.,4,1.3226,3600)


def test_uses_original_untrained_shards_from_fresh_workspace():
    class Source:
        def __init__(self):
            self.keys=[]
        def read_file(self, path):
            self.keys.append(path)
            c=int(path.rsplit('/',2)[1].removeprefix('chunk-'))
            rec=dict(stage='screen',trajectory='fresh',panel='discovery',sampler_step=0,
                     target_checkpoint_id=fallback.FRESH_TARGET,chunk=c)
            return [json.dumps(rec).encode()]
        def listdir(self, path):
            return [SimpleNamespace(path=path+'/'+n) for n in ('responses.jsonl','scores.npz','shard.json')]
    v=Source()
    paths=['genuine-lag/screen/fresh/discovery/step-000000/screen/chunk-%d/shard.json'%c for c in range(4)]
    hashes=[hashlib.sha256(v.read_file(p)[0]).hexdigest() for p in paths]
    v.keys.clear()
    fallback.check_imports(v,hashes)
    assert v.keys==paths
    hashes[3]='bad'
    with pytest.raises(ValueError,match='differs'):
        fallback.check_imports(v,hashes)
