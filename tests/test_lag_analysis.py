import numpy as np
import pytest

from maxrl.lag_analysis import REPO, historical, interval, paired_tests


def test_historical_checkpoint_and_replication():
    rows, table, _ = historical(REPO / "results/matrix/metrics.csv")
    assert {r["method"]: round(r["pass1"] * 100, 2) for r in rows if r["responses"] == 16384} == {
        "fresh": 33.33,
        "count": 20.31,
        "snis": 17.64,
        "uncorrected": 17.35,
    }
    assert [r["reproduced_percent"] for r in table] == ["8.20", "22.40", "31.58"]


def test_paired_seed_interval_stratified_puzzle_bootstrap():
    diffs = np.array([[0.1, 0.1, 0.2, 0.2], [-0.1, -0.1, 0, 0], [0, 0, 0.1, 0.1]])
    out = interval(diffs, [3, 3, 4, 4])
    # Both strata are internally constant across puzzles conditional on the checkpoints.
    assert out["puzzle_ci95_conditional"] == pytest.approx([0.05, 0.05])
    assert out["seed_ci95"][0] < 0 and out["seed_ci95"][1] > 0.05
    assert out["seed_differences"] == pytest.approx([0.15, -0.05, 0.05])


def test_paired_panels_cannot_drift():
    def outcome(ids):
        return {
            "pass1": 0.5,
            "pass8": 0.5,
            "rows": [{"puzzle_id": idx, "size": 3, "pass1": 0.5, "pass8": 0.5} for idx in ids],
        }

    with pytest.raises(ValueError, match="matching"):
        paired_tests(
            {("countdown", 101, "C"): outcome(["a"]), ("countdown", 101, "M-match"): outcome(["b"])},
            "countdown",
            "M-match",
            "C",
        )


def test_equal_budget_uses_only_actual_paired_seeds():
    from maxrl.lag_analysis import equal_budget

    rows = [
        dict(
            task="countdown",
            seed=s,
            arm=a,
            step=(8 if a == "M-match" else 40),
            responses=10240,
            tokens=30000,
            pass1=p,
            pass8=p,
        )
        for a, s, p in [("M-match", 101, 0.1), ("M-match", 102, 0.9), ("F160", 101, 0.5)]
    ]
    table = equal_budget(rows, {10240: ("M-match", "F160")})
    assert [r["pass1"] for r in table] == [0.1, 0.5]
    assert all(r["seeds"] == "101" for r in table)
