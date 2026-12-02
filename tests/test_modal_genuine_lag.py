"""CPU checks for the collection budget, pilot and projection."""
import importlib.util
from pathlib import Path
import sys
import pytest

pytest.importorskip('modal')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import modal_genuine_lag as runner


def test_time_limits_fit_even_when_the_fallback_runs():
    rate = 1.3226
    worst_seconds = sum(k * (runner.seconds_allowed(rate,pool) + runner.STARTUP_SECONDS + 120)
                        for k,pool in [(28,'screen'),(16,'old_rate'),(16,'candidate')])
    assert worst_seconds*rate/3600 <= 198
    assert str(runner.shard_path(runner.PILOT)) == 'screen/fresh/discovery/step-000064/screen/chunk-0'
    assert runner.WORKERS + 1 == 8


def test_projection_accounts_for_vector_scores_and_fallback():
    receipt = dict(elapsed_seconds=dict(sampling=400,scoring=100,total=500), worker_seconds=525)
    p = runner.project(receipt,1.3226)
    assert p['component_seconds']['sampling'] == 147456 * 400 / 2048
    assert p['component_seconds']['worker_overhead'] == 1500
    assert p['component_seconds']['vectors'] > 65536*100/2048
    assert p['component_seconds']['deferred_model_check'] > 0
    assert p['proceed']
    assert not runner.project(receipt,1000)['proceed']
