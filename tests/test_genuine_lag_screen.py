import numpy as np
import pytest

from maxrl.genuine_lag_screen import drift, lag_statistics


def test_gate_known_puzzle_values_and_empty_groups():
    old = np.zeros((32, 256))
    old[:30, ::4] = 1
    new = old.copy()
    point, rows = lag_statistics(old, new, np.zeros_like(old), list(range(32)))
    assert point['k0_puzzles'] == 2
    assert point['drift_covariance'] == 0 and not point['drift_pass']
    assert point['weighted_minus_direct'] == point['direct_pass1_change'] == 0
    assert point['overlap_pass'] and point['covered_fraction'] == 1
    assert rows[0]['ess'] == 64 and rows[0]['largest_success_weight_share'] == 1/64
    assert not rows[-1]['usable'] and rows[-1]['largest_success_weight_share'] is None
    changed = np.zeros_like(old)
    changed[::2] = 1
    cov, cutoff, passed = drift(old, changed)
    assert passed and cov > max(.0025, cutoff)


def test_empty_target_cannot_pass_coverage_or_drift():
    zero = np.zeros((32, 256))
    p, _ = lag_statistics(zero, zero, zero, list(range(32)))
    assert p['covered_fraction'] is None and not p['overlap_pass'] and not p['drift_pass']
    assert p['overlap_ci95'] == [0, 0]
    with pytest.raises(ValueError):
        lag_statistics(zero, zero, np.full_like(zero, np.nan), list(range(32)))
