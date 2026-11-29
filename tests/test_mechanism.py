"""Mechanism study: multiplier, induced drift, analysis on synthetic score vectors."""

import json
import subprocess

import numpy as np
import pytest

from maxrl import mechanism as mech
from maxrl.data import Puzzle
from maxrl.toy import (SUCCESS, SWAP, TOY_METHODS, batch_moments, enumerate_moments,
                       policy, run_grid)


# ------------------------------------------------------------- multiplier

def test_availability_and_spec_examples():
    assert mech.availability(0.0) == 8
    assert mech.availability(1.0) == 1
    assert mech.multiplier(0.20, 0.05) == pytest.approx(0.618, abs=1e-3)
    assert mech.multiplier(0.05, 0.20) == pytest.approx(1.618, abs=1e-3)
    p = np.linspace(0.01, 0.99, 7)
    np.testing.assert_allclose(mech.availability(p), (1 - (1 - p) ** 8) / p, rtol=1e-14)
    with pytest.raises(ValueError):
        mech.availability(1.2)


def test_count_times_true_multiplier_is_fresh_on_the_toy_grid():
    """Exact toy moments: c * E[Count] equals E[Fresh] in every grid cell.

    "Exactly" means to rounding, the tolerance maxrl.toy.check_examples uses.
    The two-prompt cells swap logits, so the second prompt has its own success
    rates and its own multiplier; the batch check applies one per prompt.
    """
    rows = [r for r in run_grid() if r["geometry"] == "one_prompt"]
    assert len(rows) == 27 * len(TOY_METHODS)
    checked = 0
    for row in rows:
        if row["method"] != "count":
            continue
        n = row["n"]
        nu = policy(row["p_nu"], row["s_nu"])
        pi = policy(row["p_theta"], row["s_theta"])
        prompts = [(nu, pi), (nu[SWAP], pi[SWAP])]
        moments = [enumerate_moments(n, a, b) for a, b in prompts]
        np.testing.assert_allclose(moments[0]["count"].mean, json.loads(row["mean"]), atol=1e-15)
        corrected = []
        for (a, b), m in zip(prompts, moments):
            c = mech.multiplier(b[SUCCESS].sum(), a[SUCCESS].sum(), n=n)
            np.testing.assert_allclose(c * m["count"].mean, m["fresh"].mean, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(m["fresh"].mean, m["fresh"].target, rtol=1e-13, atol=1e-14)
            corrected.append(c * m["count"].mean)
        for shared in (False, True):
            batch = batch_moments(*moments, shared)
            combined = ((corrected[0] + corrected[1][SWAP]) / 2 if shared
                        else np.concatenate(corrected) / 2)
            np.testing.assert_allclose(combined, batch["fresh"].target, rtol=1e-13, atol=1e-14)
        checked += 1
    assert checked == 27


# ------------------------------------------------------------ induced drift

def _puzzles(n3=13, n4=19):
    return ([Puzzle(f"3-{i}", [1, 2, i + 3], 10) for i in range(n3)]
            + [Puzzle(f"4-{i}", [1, 2, 3, i + 4], 10) for i in range(n4)])


def test_retention_assignment_is_balanced_and_deterministic():
    puzzles = _puzzles()
    a = mech.retention_assignment(puzzles, "discovery")
    assert a == mech.retention_assignment(puzzles, "discovery")
    assert a != mech.retention_assignment(puzzles, "confirmation")
    assert list(a) == [p.puzzle_id for p in puzzles]
    for size in (3, 4):
        levels = [a[p.puzzle_id] for p in puzzles if len(p.numbers) == size]
        counts = [levels.count(t) for t in mech.RETENTION_LEVELS]
        assert max(counts) - min(counts) <= 1 and sum(counts) == len(levels)


def test_masks_are_deterministic_and_keep_about_t():
    m = mech.retention_mask("discovery", "candidate", "x", 0.25, 4000)
    np.testing.assert_array_equal(m, mech.retention_mask("discovery", "candidate", "x", 0.25, 4000))
    assert not np.array_equal(m, mech.retention_mask("discovery", "old_rate", "x", 0.25, 4000))
    assert abs(m.mean() - 0.25) < 0.03
    assert mech.retention_mask("discovery", "old_rate", "x", 1.0, 500).all()
    with pytest.raises(ValueError):
        mech.retention_mask("discovery", "reference", "x", 0.5, 10)


def test_permutations_are_fixed_by_seed():
    a = mech.permutations(32)
    assert a.shape == (20, 32)
    np.testing.assert_array_equal(a, mech.permutations(32))
    assert all(sorted(row) == list(range(32)) for row in a)


# ------------------------------------------------------------ synthetic data

def synthetic_panel(seed, rates, dim=6, draws=None, panel="discovery", retention=None):
    """Score vectors S = mu_x + noise on successes, zero on failures."""
    draws = draws or {"old_rate": 64, "target_rate": 64, "candidate": 64, "reference": 64}
    rng = np.random.default_rng(seed)
    P = len(rates)
    ids = [f"p{x}" for x in range(P)]
    mu = rng.normal(size=(P, dim))
    pools = {}
    for name, d in draws.items():
        rewards = (rng.random((P, d)) < np.asarray(rates)[:, None]).astype(np.uint8)
        scores = (mu[:, None, :] + rng.normal(scale=0.5, size=(P, d, dim))) * rewards[..., None]
        lw = rng.normal(scale=1e-4, size=(P, d))
        pools[name] = mech.Pool(rewards, lw, scores.astype(np.float32))
    retention = retention or {pid: mech.RETENTION_LEVELS[x % 3] for x, pid in enumerate(ids)}
    return mech.PanelData(panel, ids, retention, pools), mu


def test_identity_checks_hold_on_both_columns():
    data, _ = synthetic_panel(1, [0.3, 0.5, 0.2, 0.6, 0.4, 0.7])
    one = mech.prepare(data, "column1")
    assert one.checks["passed"] and one.checks["identical"]
    for m in ("count", "snis"):
        np.testing.assert_array_equal(one.contributions[m], one.contributions["uncorrected"])
    two = mech.prepare(data, "column2")
    assert two.checks["passed"]
    t = two.t[:, None, None]
    np.testing.assert_allclose(two.contributions["count"], two.contributions["uncorrected"] / t,
                               rtol=1e-12)
    # Dropped draws count as failures, so column 2 never has more successes.
    assert (two.old_success <= one.old_success).all()
    assert two.old_success.sum() < one.old_success.sum()


def test_assigned_with_true_multipliers_recovers_the_fresh_expectation():
    """Column 2 with many groups: mean assigned update -> E[Fresh] = a(p) p mu."""
    rates = np.array([0.08, 0.3, 0.6])
    retention = {"p0": 1.0, "p1": 0.5, "p2": 0.25}
    groups = 6000
    draws = {"old_rate": 8, "target_rate": 8, "candidate": 8 * groups, "reference": 8}
    data, mu = synthetic_panel(5, rates, dim=3, draws=draws, retention=retention)
    prep = mech.prepare(data, "column2")
    t = prep.t
    true = mech.multiplier(rates, t * rates)
    count_mean = prep.contributions["count"].mean(1)       # [puzzle, dim]
    assigned_mean = true[:, None] * count_mean
    # Each success score has mean mu (scores were drawn before masking).
    fresh = (mech.availability(rates) * rates)[:, None] * mu
    count_expected = (mech.availability(t * rates) * rates)[:, None] * mu
    se = prep.contributions["count"].std(1) / np.sqrt(groups)
    assert np.all(np.abs(count_mean - count_expected) < 5 * se + 1e-9)
    assert np.all(np.abs(assigned_mean - fresh) < 5 * true[:, None] * se + 1e-9)
    # Without the correction Count is visibly off where t < 1.
    assert np.abs(count_mean[2] - fresh[2]).max() > 10 * se[2].max()


def test_scalar_fit_and_errors_are_exact():
    g = np.array([[[1., 0.], [3., 0.]]])          # one variant, two batches
    R = np.array([2., 1.])
    assert mech.fit_scalar(g, R) == pytest.approx(8 / 10)
    assert mech.batch_error(g, R, 1.0) == pytest.approx(((1 + 1) + (1 + 1)) / 2)
    assert mech.fit_scalar(-g, R) == 0.0
    assert mech.fit_scalar(0 * g, R) == 0.0
    # The mean-error product is not clipped when it is negative.
    ref = np.array([[0., 0.], [0., 0.]])
    value = mech.mean_error_product(np.array([[[1., 0.], [-1., 0.]]]), ref, 1.0,
                                    ([0], [1]), ([0], [1]))
    assert value == -1.0


def test_analysis_end_to_end_and_frozen_confirmation():
    rates = [0.1, 0.35, 0.5, 0.2, 0.65, 0.3]
    disc, _ = synthetic_panel(2, rates, panel="discovery")
    result = mech.analyze_column(mech.prepare(disc, "column2"), bootstraps=40)
    assert set(result["methods"]) == {"count", "snis", "uncorrected", "assigned", "shuffled",
                                      "difficulty", "known_t"}
    for key in ("count_minus_assigned:batch_error_scaled", "shuffled_minus_assigned:batch_error_scaled",
                "count_minus_assigned:mean_error_product_scaled"):
        interval = result["primary_differences"][key]
        assert interval["ci95"][0] <= interval["ci95"][1]
    assert all(s >= 0 for s in result["scalars"].values())
    assert len(result["leave_one_puzzle_out"]) == len(rates)
    assert result["puzzles_table"][0]["t"] == 1.0
    json.dumps(result, allow_nan=False)

    # The fitted scalar minimizes the discovery batch error.
    prep = mech.prepare(disc, "column2")
    w, _, _ = mech.rate_weights(prep.old_success, prep.target_success, prep.unmasked_old_success,
                                prep.t, result["r"], "column2")
    up = mech.batch_updates(prep, w, mech.permutations(len(rates)))
    R = prep.reference.mean(0).mean(0)
    s = result["scalars"]["assigned"]
    best = mech.batch_error(up["assigned"], R, s)
    assert best <= mech.batch_error(up["assigned"], R, s * 1.01)
    assert best <= mech.batch_error(up["assigned"], R, s * 0.99)
    assert result["methods"]["assigned"]["batch_error_scaled"]["estimate"] == pytest.approx(best)

    conf, _ = synthetic_panel(3, rates, panel="confirmation")
    frozen = {"scalars": result["scalars"], "r": result["r"]}
    confirmed = mech.analyze_column(mech.prepare(conf, "column2"), frozen=frozen, bootstraps=10)
    assert confirmed["scalars"] == result["scalars"] and confirmed["r"] == result["r"]
    assert confirmed["scalars_frozen_from_discovery"]

    one = mech.analyze_column(mech.prepare(disc, "column1"), bootstraps=5)
    assert "known_t" not in one["methods"]
    assert one["r"] == pytest.approx(disc.pools["target_rate"].rewards.sum()
                                     / disc.pools["old_rate"].rewards.sum())


def test_leave_one_out_matches_a_recomputation():
    rates = [0.2, 0.4, 0.5, 0.3]
    data, _ = synthetic_panel(4, rates)
    prep = mech.prepare(data, "column1")
    result = mech.analyze_column(prep, bootstraps=2)
    drop = 1
    keep = [x for x in range(len(rates)) if x != drop]
    w, _, _ = mech.rate_weights(prep.old_success, prep.target_success, prep.unmasked_old_success,
                                prep.t, result["r"], "column1")
    count = prep.contributions["count"][keep].mean(0)[None]
    assigned = (w["assigned"][keep][:, None, None] * prep.contributions["count"][keep]).mean(0)[None]
    R = prep.reference[keep].mean(0).mean(0)
    s = result["scalars"]
    expected = mech.batch_error(count, R, s["count"]) - mech.batch_error(assigned, R, s["assigned"])
    row = result["leave_one_puzzle_out"][drop]
    assert row["dropped_puzzle"] == "p1"
    assert row["count_minus_assigned:batch_error_scaled"] == pytest.approx(expected, rel=1e-10)


# ------------------------------------------------ confirmation guard

def test_confirmation_refuses_uncommitted_predictions(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q"], check=True)
    predictions = repo / "predictions.md"
    with pytest.raises(SystemExit):
        mech._committed_predictions(predictions)
    predictions.write_text("count minus assigned > 0\n")
    with pytest.raises(SystemExit):
        mech._committed_predictions(predictions)
    subprocess.run([*git, "add", "predictions.md"], check=True)
    subprocess.run([*git, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "p"],
                   check=True)
    record = mech._committed_predictions(predictions)
    assert len(record["sha256"]) == 64 and len(record["commit"]) == 40
    predictions.write_text("changed\n")
    with pytest.raises(SystemExit):
        mech._committed_predictions(predictions)
