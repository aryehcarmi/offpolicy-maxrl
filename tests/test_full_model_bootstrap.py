"""The tiled extension reducer against explicit, paired candidate-batch resampling."""
import numpy as np

from maxrl import full_model_bootstrap as boot
from maxrl.full_model_panel import method_weights
from maxrl.mechanism import derived_seed


def test_tiled_64_batch_intervals_against_explicit_gradients(tmp_path):
    rng = np.random.default_rng(912)
    b, p, d = 64, 4, 12
    source = rng.normal(size=(b, p, d)).astype(np.float32)
    source[rng.random((b, p)) < .45] = 0
    source[11] = 0
    t = np.array([.25, 1., .5, 1.])
    weights = method_weights(t, dict(assigned=np.array([.4, .75, 2.4, 3.8]),
                                     difficulty=np.array([.81, .36, .52, .77]), known_t=1.34/t))
    scales = {name: .25 + i/10 for i, name in enumerate(weights)}
    ref = rng.normal(size=d)
    layout = [("model.embed_tokens.weight", 0, 2), ("model.layers.0.self_attn.v_proj.weight", 2, 5),
              ("model.layers.0.mlp.down_proj.weight", 5, 7), ("model.layers.0.self_attn.k_norm.weight", 7, 9),
              ("model.norm.weight", 9, 12)]
    sets = {"all": list(range(d)), "attention": [2, 3, 4, 7, 8], "mlp": [5, 6], "final_rmsnorm": [9, 10, 11]}
    slabs = [None, (0, 4), (4, 12)]
    spools = [tmp_path / str(i) for i in range(len(slabs))]
    for i, basis in enumerate(source):
        paths = {}
        for x in range(p):
            if basis[x].any():
                paths[x] = tmp_path / f"p{x}.f32"
                basis[x].tofile(paths[x])
        for spool, slab in zip(spools, slabs):
            boot.spool_batch(spool, i, paths, layout, tile_width=2, slab=slab)
    dense = source.astype(np.float64)
    batch_grams = {}
    for kind, idx in sets.items():
        vectors = np.stack([np.vstack([batch, ref])[:, idx] for batch in dense])
        batch_grams[kind] = vectors @ vectors.transpose(0, 2, 1)
    all_cross = [boot.cross_batch_grams(folder, layout, weights, tile_width=2, slab=slab)
                 for folder, slab in zip(spools, slabs)]
    stats = boot.bootstrap_intervals(spools[0], layout, weights, scales, batch_grams,
                                     "discovery", cross_grams=all_cross[0])
    seed = derived_seed(62305, "full-model-extension", "discovery")
    assert stats["seed"] == seed and stats["replicates"] == 1000 and stats["confidence"] == .95
    draws = np.random.default_rng(seed).integers(64, size=(1000, 64))
    for kind, idx in sets.items():
        target = ref[idx]
        directions = {name: np.einsum("vp,bpd->vbd", w, dense[:, :, idx]) for name, w in weights.items()}
        all_raw = {name: np.mean(np.square(u - target).sum(-1), axis=0) for name, u in directions.items()}
        for name, u in directions.items():
            direct_gram = u @ u.transpose(0, 2, 1)
            np.testing.assert_allclose(all_cross[0][kind][name], direct_gram, rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(all_cross[1][kind][name] + all_cross[2][kind][name], direct_gram,
                                       rtol=1e-13, atol=1e-12)
            raw = all_raw[name]
            scaled = np.square(scales[name] * u - target).sum(-1).mean(0)
            def means(row):
                return np.r_[row.mean(), row[draws].mean(1)]
            def cosine(vector):
                return (vector @ target) / (np.linalg.norm(vector, axis=-1) * np.linalg.norm(target))
            by_variant = [cosine(np.concatenate([v.mean(0, keepdims=True), v[draws].mean(1)])) for v in u]
            metrics = {"raw_batch_error": means(raw), "scaled_batch_error": means(scaled),
                       "raw_over_uncorrected": means(raw)/means(all_raw["uncorrected"]),
                       "cosine_of_mean": np.mean(by_variant, axis=0)}
            for metric, v in metrics.items():
                np.testing.assert_allclose(stats["point_estimates"][kind][name][metric], v[0], atol=1e-13)
                np.testing.assert_allclose(stats["parameter_sets"][kind][name][metric],
                                           np.quantile(v[1:], [.025,.975]), atol=1e-13)
                assert stats["defined_replicates"][kind][name][metric] == 1000
            if kind == "all" and name == "shuffled":
                # Averaging the permutations' vectors before computing cosine is a different estimand.
                assert abs(metrics["cosine_of_mean"][0] - cosine(u.mean(axis=(0,1)))) > .005
    assert stats["parameter_sets"]["all"]["uncorrected"]["raw_over_uncorrected"] == [1, 1]


def test_undefined_cosine_and_ratio_preserve_other_intervals():
    weights = {"uncorrected": np.ones((1, 1))}
    batch_grams = {k: np.zeros((64, 2, 2)) for k in boot.SETS}
    cross = {k: {"uncorrected": np.zeros((1, 64, 64))} for k in boot.SETS}
    result = boot.bootstrap_intervals(None, None, weights, {"uncorrected": 1.}, batch_grams,
                                      "confirmation", cross_grams=cross)
    assert result["seed"] == derived_seed(62305, "full-model-extension", "confirmation")
    for kind, methods in result["parameter_sets"].items():
        assert methods["uncorrected"] == {"raw_batch_error": [0., 0.], "scaled_batch_error": [0., 0.],
                                           "raw_over_uncorrected": None, "cosine_of_mean": None}
        assert result["defined_replicates"][kind]["uncorrected"]["cosine_of_mean"] == 0


def test_buffered_reads_preserve_tiles_across_parameter_and_slab_boundaries(monkeypatch):
    from io import BytesIO

    class CountReads(BytesIO):
        calls = 0

        def readinto(self, buffer):
            self.calls += 1
            return super().readinto(buffer)

    layout = [("model.embed_tokens.weight", 0, 5), ("model.norm.weight", 5, 14)]
    slab = (1, 13)
    positions = [[0, 2], [1], []]
    basis = [np.arange(len(pos) * 14, dtype=np.float32).reshape(len(pos), 14) + b
             for b, pos in enumerate(positions)]
    tile_defs = list(boot._tiles(layout, tile_width=3, slab=slab))
    streams = [CountReads(b"".join(x[:, lo:hi].tobytes() for _, lo, hi in tile_defs)) for x in basis]
    # Two coordinate tiles per read. Some transitions cross the 5-coordinate parameter boundary.
    monkeypatch.setattr(boot, "GATHER_BUFFER_BYTES", 72)
    for (name, tile), (wanted_name, lo, hi) in zip(boot._buffered_tiles(streams, positions, layout, 3, slab),
                                                   tile_defs, strict=True):
        assert name == wanted_name
        for b, pos in enumerate(positions):
            np.testing.assert_array_equal(tile[b, :len(pos)], basis[b][:, lo:hi])
    assert [f.calls for f in streams] == [(len(tile_defs)+1)//2, (len(tile_defs)+1)//2, 0]
