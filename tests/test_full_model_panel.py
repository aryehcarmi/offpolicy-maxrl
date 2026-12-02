"""The fixed eight-batch geometry compared with explicit column-2 score vectors."""
import numpy as np
import pytest

from maxrl import mechanism


GROUPS = [0, 9, 18, 27, 36, 45, 54, 63]


def synthetic_panel(panel_name="discovery"):
    rng = np.random.default_rng(76123)
    puzzle_ids = [f"tiny-{i}" for i in range(8)]
    t = np.resize([1., .5, .25], len(puzzle_ids))
    pools = {}
    for name, draws in mechanism.POOLS.items():
        solve_rate = rng.uniform(.04, .9, size=(len(t), 1))
        rewards = rng.random((len(t), draws)) < solve_rate
        # The per-puzzle direction varies across batches as well as across pools.
        means = rng.normal(size=(len(t), 1, 6))
        scores = (means + rng.normal(size=(len(t), draws, 6))).astype(np.float32)
        scores[~rewards] = 0
        pools[name] = mechanism.Pool(rewards.astype(np.uint8), np.zeros(rewards.shape), scores)
    return mechanism.PanelData(panel_name, puzzle_ids, dict(zip(puzzle_ids, t)), pools)


def gram(vectors):
    return vectors @ vectors.T


def cosine(a, b):
    return np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b))


def test_eight_batch_geometry_matches_original_column2():
    from maxrl.full_model_panel import method_weights, summarize_set

    prep = mechanism.prepare(synthetic_panel(), "column2")
    multipliers, _, _ = mechanism.rate_weights(
        prep.old_success, prep.target_success, prep.unmasked_old_success, prep.t, 1.7, "column2")
    direct = mechanism.batch_updates(prep, multipliers, mechanism.permutations(len(prep.t)))
    weights = method_weights(prep.t, multipliers)
    scales = {name: .125 + i / 8 for i, name in enumerate(direct)}
    reference_batches = prep.reference[:, GROUPS].mean(axis=0)
    halves = np.stack([reference_batches[::2].mean(0), reference_batches[1::2].mean(0)])
    ref = halves.mean(axis=0)
    unc = prep.contributions["uncorrected"][:, GROUPS, :].transpose(1, 0, 2)
    batch_grams = [gram(np.vstack([batch, ref])) for batch in unc]
    result = summarize_set(batch_grams, gram(np.vstack([unc.mean(0), ref])),
                           gram(halves), weights, scales, GROUPS)
    np.testing.assert_allclose(result["reference_norm2"], ref @ ref, rtol=1e-12)
    np.testing.assert_allclose(result["reference_split_half_cosine"], cosine(halves[0], halves[1]),
                               rtol=1e-12)
    uncorrected_error = np.square(direct["uncorrected"][:, GROUPS] - ref).sum(-1).mean()
    assert set(result["methods"]) == set(direct)
    for name, all_updates in direct.items():
        values = all_updates[:, GROUPS, :]
        raw = np.square(values - ref).sum(-1)
        scaled = np.square(scales[name] * values - ref).sum(-1)
        means = values.mean(axis=1)
        mean_cos = cosine(means, ref).mean()
        expected = [raw.mean(), scaled.mean(), raw.mean() / uncorrected_error, mean_cos]
        output = result["methods"][name]
        metrics = ("raw_batch_error", "scaled_batch_error", "raw_over_uncorrected", "cosine_of_mean")
        np.testing.assert_allclose([output[key] for key in metrics], expected, rtol=1e-12, atol=1e-14)
        assert [row["batch"] for row in output["per_batch"]] == GROUPS
        for i, row in enumerate(output["per_batch"]):
            np.testing.assert_allclose([row["raw_error"], row["scaled_error"], row["gradient_norm2"],
                                        row["gradient_norm"], row["gradient_dot_reference"]],
                                       [raw[:, i].mean(), scaled[:, i].mean(),
                                        np.square(values[:, i]).sum(-1).mean(),
                                        np.linalg.norm(values[:, i], axis=-1).mean(),
                                        (values[:, i] @ ref).mean()],
                                       rtol=1e-12, atol=1e-14)
        if name == "shuffled":
            # Averaging permutations before loss, or batches before undoing their permutation,
            # changes these answers. The fixed permutations must stay aligned across batches.
            assert abs(raw.mean() - np.square(values.mean(0) - ref).sum(-1).mean()) > .001
            assert abs(mean_cos - cosine(means.mean(0), ref)) > 1e-5
            assert abs(mean_cos - cosine(values, ref).mean()) > 1e-5


@pytest.mark.parametrize("panel_name", ["discovery", "confirmation"])
def test_file_backed_pilot_and_continuation_against_explicit_vectors(tmp_path, monkeypatch, panel_name):
    from maxrl import full_model_panel as panel

    data = synthetic_panel(panel_name)
    # Ensure one genuinely absent cross-batch candidate sum. Keep the two simulated
    # gain coordinates positive so the replay validation measures computation error.
    data.pools["candidate"].rewards[-1] = 0
    data.pools["candidate"].scores[-1] = 0
    for pool in data.pools.values():
        pool.scores[..., 4:] = (1 + np.abs(pool.scores[..., 4:])) * pool.rewards[..., None]
    prep = mechanism.prepare(data, "column2")
    rates, _, _ = mechanism.rate_weights(prep.old_success, prep.target_success,
                                          prep.unmasked_old_success, prep.t, 1.7, "column2")
    weights = panel.method_weights(prep.t, rates)
    scales = {name: .1 + i / 10 for i, name in enumerate(weights)}
    direct = mechanism.batch_updates(prep, rates, mechanism.permutations(len(prep.t)))
    cand = prep.contributions["uncorrected"][:, GROUPS].transpose(1, 0, 2)
    ref_batches = prep.reference[:, GROUPS].mean(0)
    rms = {"candidate": cand[..., 4:].copy(), "reference": ref_batches[..., 4:].copy()}
    # Introduce a known, admissible worst self-product in batch 54. Separately
    # move the reference halves apart while preserving the fixed eight-batch R.
    batch_index = 6
    x_worst = int(np.flatnonzero(np.linalg.norm(rms["candidate"][batch_index], axis=1))[0])
    rms["candidate"][batch_index, x_worst] *= .9998
    rms["reference"][0] += .5
    rms["reference"][1] -= .5

    groups = {}
    for name in ("candidate", "reference"):
        pool = data.pools[name]
        for x, pid in enumerate(data.puzzle_ids):
            keep = pool.rewards[x].astype(bool)
            if name == "candidate":
                keep &= mechanism.retention_mask(panel_name, name, pid, prep.t[x], len(keep))
            for b in GROUPS:
                sl = slice(b * 8, (b + 1) * 8)
                groups[name, b, x] = list(pool.scores[x, sl][keep[sl]])

    # Only the model's score-vector computation is substituted. Pilot and finish
    # write, release, and read back real float32 vectors using the production path.
    layout = [("model.embed_tokens.weight", 0, 1), ("model.layers.0.self_attn.v_proj.weight", 1, 2),
              ("model.layers.0.mlp.down_proj.weight", 2, 3), ("model.layers.0.self_attn.k_norm.weight", 3, 4),
              ("model.norm.weight", 4, 6)]
    def group_vector(rows):
        return np.mean(rows, axis=0, dtype=np.float64) if rows else np.zeros(6)

    def write_candidate(model, rows, path):
        group_vector(rows).astype(np.float32).tofile(path)

    def write_reference(model, rows_by_group, path):
        np.mean([group_vector(rows) for rows in rows_by_group], axis=0).astype(np.float32).tofile(path)

    meta = dict(panel=panel_name, batches=GROUPS, puzzle_ids=data.puzzle_ids, weights=weights,
                scalars=scales, r=1.7, n_successes={}, n_nonempty={}, source_shards={}, model="tiny",
                revision="tiny", manifest_sha256="unused", frozen_sha256="unused", assignment_sha256="unused")
    monkeypatch.setattr(panel, "_read_pack", lambda path: (meta, groups, rms))
    monkeypatch.setattr(panel, "_model_and_layout", lambda meta: (None, layout))
    monkeypatch.setattr(panel, "write_puzzle_vector", write_candidate)
    monkeypatch.setattr(panel, "write_reference_vector", write_reference)
    monkeypatch.setattr(panel, "BLOCK", 1)
    (tmp_path / "pack.json").write_text("{}")
    scratch = tmp_path / "scratch"
    pilot = panel.pilot(tmp_path, scratch)
    assert pilot["batch"] == 0
    result = panel.finish(tmp_path, scratch, tmp_path / "out")
    validation = result["rms_validation"]
    assert validation["tolerance"] == 1e-3
    assert validation["batches_checked"] == GROUPS
    n_vectors = len(data.puzzle_ids) + 1
    assert validation["pairs_checked"] == len(GROUPS) * n_vectors * (n_vectors + 1) // 2
    worst = validation["worst_pair"]
    assert [worst[k] for k in ("batch", "a", "b")] == [GROUPS[batch_index], data.puzzle_ids[x_worst],
                                                         data.puzzle_ids[x_worst]]
    saved_vector = rms["candidate"][batch_index, x_worst]
    replay_vector = cand[batch_index, x_worst, 4:].astype(np.float32).astype(np.float64)
    saved_dot = saved_vector @ saved_vector
    replay_dot = replay_vector @ replay_vector
    assert worst["saved_dot"] == pytest.approx(saved_dot, rel=1e-12)
    assert worst["replay_dot"] == pytest.approx(replay_dot, rel=1e-12)
    assert worst["absolute_error"] == pytest.approx(abs(replay_dot-saved_dot), rel=1e-10)
    error = worst["absolute_error"] / (worst["saved_norm_a"] * worst["saved_norm_b"])
    assert validation["max_scaled_error"] == pytest.approx(error, rel=1e-12)
    assert 0.00039 < error < .00041
    assert result["reference_halves"] == [GROUPS[::2], GROUPS[1::2]]
    assert not list(scratch.glob("candidate-*"))
    assert not (scratch / "sums" / f"puzzle-{len(prep.t)-1}.f32").exists()
    subsets = {"all": list(range(6)), "attention": [1, 3], "mlp": [2], "final_rmsnorm": [4, 5]}
    for key, idx in subsets.items():
        assert result["parameter_counts"][key] == len(idx)
        ref = ref_batches[:, idx].mean(0)
        halves = [ref_batches[side][:, idx].mean(0) for side in (slice(None, None, 2), slice(1, None, 2))]
        geometry = result["sets"][key]
        assert geometry["reference_split_half_cosine"] == pytest.approx(cosine(*halves), abs=1e-6)
        assert geometry["reference_norm2"] == pytest.approx(ref @ ref, rel=2e-6)
        for name, full in direct.items():
            values = full[:, GROUPS, :][:, :, idx]
            expected = [np.square(values - ref).sum(-1).mean(), np.square(scales[name] * values - ref).sum(-1).mean(),
                        cosine(values.mean(1), ref).mean()]
            method = geometry["methods"][name]
            np.testing.assert_allclose([method["raw_batch_error"], method["scaled_batch_error"],
                                        method["cosine_of_mean"]], expected, rtol=2e-6, atol=1e-9)


def test_rms_gate_uses_saved_norms_for_signed_zero_and_nearly_orthogonal_pairs():
    from maxrl.full_model_panel import check_rms

    # Norms 2 and 3 give a pairwise error allowance of .006, even at zero dot.
    saved = np.diag([4., 9., 0.])
    saved[0, 1] = saved[1, 0] = -1e-12
    observed = saved.copy()
    observed[0, 1] = observed[1, 0] = .005
    report = check_rms(observed, saved, "near orthogonal")
    assert report["max_scaled_error"] == pytest.approx((.005 + 1e-12) / 6)
    observed[1, 0] = -.0061
    with pytest.raises(ArithmeticError):
        check_rms(observed, saved, "signed pair outside allowed bound")
    observed = saved.copy()
    observed[2, 1] = observed[1, 2] = 1e-18
    with pytest.raises(ArithmeticError):
        check_rms(observed, saved, "true zero vector has zero allowance")
    observed = saved.copy()
    observed[0, 0] += .0039
    assert check_rms(observed, saved, "diagonal")["max_scaled_error"] == pytest.approx(.0039 / 4)
    observed[0, 0] = 4.004003  # Passes if replay norm is incorrectly used in the bound.
    with pytest.raises(ArithmeticError):
        check_rms(observed, saved, "diagonal uses saved squared norm")


def test_rms_gate_includes_the_boundary():
    from maxrl.full_model_panel import check_rms
    saved = np.eye(2)
    observed = saved.copy()
    observed[0, 1] = observed[1, 0] = 1e-3
    assert check_rms(observed, saved, "equal to bound")["max_scaled_error"] == 1e-3
    observed[0, 1] = observed[1, 0] = np.nextafter(1e-3, np.inf)
    with pytest.raises(ArithmeticError):
        check_rms(observed, saved, "just above bound")
