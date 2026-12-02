import json
import io
import tempfile
from pathlib import Path

import numpy as np
import pytest

from maxrl import full_model_extension as extension
from maxrl import full_model_panel as registered


def test_pack_requires_registered_publications_before_accessing_data(tmp_path, monkeypatch):
    monkeypatch.setattr(registered, "REPO", tmp_path)
    missing = tmp_path / "does-not-exist"
    with pytest.raises(ValueError, match="registered .* report is missing"):
        extension.pack_panel(missing, missing, "discovery", missing, missing, tmp_path / "pack")
    assert not (tmp_path / "pack").exists()


def test_storage_bounds():
    active = [3] * 64
    d = 100
    reserve = 6 * d * 4
    one = len(active) * 3 * d * 4
    assert extension.storage_slabs(d, active, reserve + one, safety_bytes=0) == [(0, d)]
    assert extension.storage_slabs(d, active, reserve + one // 2, safety_bytes=0) == [(0, 50), (50, d)]
    with pytest.raises(ValueError, match="insufficient scratch"):
        extension.storage_slabs(d, active, reserve, safety_bytes=0)


def test_fused_grams_preserve_original_tile_bytes_across_parameter_and_block_boundaries(tmp_path, monkeypatch):
    from maxrl.full_model_bootstrap import spool_batch

    rng = np.random.default_rng(270)
    layout = [("model.embed_tokens.weight", 0, 17), ("model.0.self_attn.q_proj.weight", 17, 31),
              ("model.0.mlp.down_proj.weight", 31, 36), ("model.norm.weight", 36, 53)]
    paths = {3: tmp_path / "p3", 0: tmp_path / "p0"}
    reference = tmp_path / "reference"
    for path in [*paths.values(), reference]:
        rng.normal(size=53).astype(np.float32).tofile(path)
    monkeypatch.setattr(registered, "BLOCK", 11)
    overlap = (5, 48)
    actual = extension._spool_and_grams(tmp_path / "new", 3, paths, reference, layout, 4, overlap, tile_width=3)
    spool_batch(tmp_path / "old", 3, paths, layout, slab=overlap, tile_width=3)
    assert (tmp_path / "new/batch-3/tiles.f32").read_bytes() == (tmp_path / "old/batch-3/tiles.f32").read_bytes()
    expected = registered._expanded_grams(paths, reference, layout, 4)
    for s in registered.SETS:
        np.testing.assert_allclose(actual[s], expected[s], rtol=1e-14, atol=1e-14)


def test_pack_matches_synthetic_draw_ids_rewards_and_retention_for_all_64_batches(tmp_path):
    panel, pool, checkpoint = "discovery", "candidate", "synthetic@v1"
    ids = [f"p{x}" for x in range(extension.mech.PUZZLES_PER_SHARD)]
    draws = extension.mech.POOLS[pool]
    rewards = (np.arange(draws)[None, :] + np.arange(len(ids))[:, None]) % 5 == 0
    keep = np.stack([extension.mech.retention_mask(panel, pool, pid, 0.5, draws) for pid in ids])
    name = f"{panel}-{pool}-0"
    shard = tmp_path / "shards" / name
    shard.mkdir(parents=True)
    (shard / "shard.json").write_text(json.dumps(dict(checkpoint_id=checkpoint, manifest_sha256="m", panel=panel,
        pool=pool, chunk=0, sample_seed=extension.mech.SAMPLE_SEED, dtype="float32")))
    raw = shard / "responses.jsonl"
    pool_id = f"{checkpoint}/mechanism/{panel}/{pool}"
    with raw.open("w") as f:
        for x, pid in enumerate(ids):
            seed = extension.mech.derived_seed(extension.mech.SAMPLE_SEED, "mechanism", panel, pool, pid)
            for draw in range(draws):
                row = extension.Response(pid, [1], [2], [-1.], [1], [0], int(rewards[x, draw]),
                                         checkpoint, f"{pool_id}/{pid}/{seed}/{draw}", pool_id)
                f.write(json.dumps(vars(row)) + "\n")
    source = {"shards": {name: {"responses.jsonl": extension.digest(raw)}}}
    out = io.StringIO()
    counts = extension._write_pool(out, tmp_path, tmp_path, panel, pool, ids, rewards, keep, source, checkpoint, "m")
    np.testing.assert_array_equal(counts, (keep & rewards).reshape(len(ids), 64, 8).sum(2).T)
    selected = {(rec["puzzle"], int(rec["row"]["sample_id"].rsplit("/", 1)[1]))
                for rec in map(json.loads, out.getvalue().splitlines())}
    assert selected == set(map(tuple, np.argwhere(keep & rewards)))
    source["shards"][name]["responses.jsonl"] = "changed"
    with pytest.raises(ValueError, match="identity or digest"):
        extension._write_pool(out, tmp_path, tmp_path, panel, pool, ids, rewards, keep, source, checkpoint, "m")


def test_extension_releases_batches_and_reproduces_dense_geometry_with_one_or_two_slabs(tmp_path, monkeypatch):
    rng = np.random.default_rng(311)
    panel = "discovery"
    p, d = 3, 6
    candidate, reference = rng.normal(size=(2, 64, p, d)).astype(np.float32)
    candidate[::5, 1] = 0
    reference[1::3, 0] = 0
    groups = {(pool, b, x): ([arr[b, x]] if np.any(arr[b, x]) else [])
              for pool, arr in (("candidate", candidate), ("reference", reference))
              for b in range(64) for x in range(p)}
    weights = registered.method_weights(np.array([1., .5, .25]), {
        "assigned": np.array([1., 1.3, .6]), "difficulty": np.array([.8, 1., .7]),
        "known_t": np.array([1.1, .9, .7])})
    scales = {name: 0.7 for name in weights}
    meta = dict(panel=panel, protocol=extension.PROTOCOL, batches=list(range(64)), puzzle_ids=["p0", "p1", "p2"],
                model="tiny", revision="tiny", parameter_count=d, registered_publications={}, manifest_sha256="m", frozen_sha256="f",
                assignment_sha256="a", source_shards={}, weights=weights, scalars=scales, r=1.1,
                n_successes={}, n_nonempty={"candidate": np.any(candidate, 2).sum(1).tolist()})
    saved = {"candidate": candidate[..., 4:].astype(float), "reference": reference[..., 4:].mean(1, dtype=float)}
    saved["candidate"][43, 2] *= .9998
    monkeypatch.setattr(extension, "_read_pack", lambda path: (meta, groups, saved))
    layout = [("model.embed_tokens.weight", 0, 1), ("model.layers.0.self_attn.v_proj.weight", 1, 2),
              ("model.layers.0.mlp.down_proj.weight", 2, 4), ("model.norm.weight", 4, 6)]
    monkeypatch.setattr(registered, "_model_and_layout", lambda m: (None, layout))

    def write_candidate(model, rows, path):
        assert len(list(path.parent.parent.glob("candidate-*"))) == 1
        np.mean(rows, 0).astype(np.float32).tofile(path)

    def write_reference(model, groups, path):
        np.mean([rows[0] if rows else np.zeros(d) for rows in groups], axis=0).astype(np.float32).tofile(path)

    monkeypatch.setattr(registered, "write_puzzle_vector", write_candidate)
    monkeypatch.setattr(extension, "write_reference_vector", write_reference)
    (tmp_path / "pack.json").write_text(json.dumps({**meta, "weights": {k: v.tolist() for k, v in weights.items()}}))
    results = []
    for index, slabs in enumerate([[(0, d)], [(0, 3), (3, d)]]):
        monkeypatch.setattr(extension, "storage_slabs", lambda *args: slabs)
        if index:
            with pytest.raises(RuntimeError, match="costed for 1"):
                extension.run(tmp_path, tmp_path / "scratch", tmp_path / "refused", device="cpu")
            assert not (tmp_path / "refused").exists()
        out = tmp_path / f"out-{index}"
        result = extension.run(tmp_path, tmp_path / "scratch", out,
                               device="cpu", max_candidate_passes=index + 1)
        assert result == json.loads((out / "summary.json").read_text())
        assert not any((tmp_path / "scratch").iterdir())
        check = result["rms_validation"]
        assert check["pairs_checked"] == 64 * 10
        assert check["batches_checked"] == list(range(64))
        assert tuple(check["worst_pair"][k] for k in ("batch", "a", "b")) == (43, "p2", "p2")
        assert result["reference_halves"] == [list(range(0, 64, 2)), list(range(1, 64, 2))]
        assert len(result["rms_checks"]) == 64
        results.append(result)

    from maxrl import full_model_extension_tiles as tiles
    mapped = []

    def write_raw_batch(dest, b, model, grouped, layout, n_puzzles):
        mapped.append(b)
        with tempfile.TemporaryDirectory(dir=tmp_path) as local:
            paths = {}
            for x, rows in grouped.items():
                if rows:
                    paths[x] = Path(local) / f"puzzle-{x}.f32"
                    np.mean(rows, 0).astype(np.float32).tofile(paths[x])
            tiles.write_batch(dest, b, paths, layout, n_puzzles)

    def write_raw_reference(dest, parity, model, grouped, layout):
        with tempfile.TemporaryDirectory(dir=tmp_path) as local:
            path = Path(local) / "mean.f32"
            write_reference(model, grouped, path)
            tiles.write_reference(dest, parity, path, layout)

    monkeypatch.setattr(tiles, "write_batch_gradients", write_raw_batch)
    monkeypatch.setattr(tiles, "write_reference_gradients", write_raw_reference)
    partitions = [list(range(0, 32, 2)), list(range(1, 32, 2)), list(range(32, 64))]
    maps = []
    for index, owned in enumerate(partitions):
        dest = tmp_path / f"map-{index}"
        extension.map_batches(tmp_path, tmp_path / "map-scratch", dest, owned)
        maps.append(dest)
    assert sorted(mapped) == list(range(64))
    with pytest.raises(ValueError, match="disjoint and complete"):
        extension.partial(tmp_path, maps[:-1], tmp_path / "missing-map", 0, d, device="cpu")
    parts = []
    for i, (lo, hi) in enumerate([(0, 5), (5, d)]):
        dest = tmp_path / f"partial-{i}"
        extension.partial(tmp_path, maps[::-1], dest, lo, hi, device="cpu")
        parts.append(dest)
    with pytest.raises(ValueError, match="incomplete full-model"):
        extension.reduce_partials(tmp_path, parts[:1], tmp_path / "missing-stripe")
    merged = extension.reduce_partials(tmp_path, parts[::-1], tmp_path / "merged")
    assert merged["map_batches"] == partitions
    assert merged["reduction_stripes"] == [[0, 5], [5, d]]
    assert merged["rms_validation"]["pairs_checked"] == 64 * 10
    assert tuple(merged["rms_validation"]["worst_pair"][k] for k in ("batch", "a", "b")) == (43, "p2", "p2")
    saved["candidate"][43, 2] *= .8
    with pytest.raises(ArithmeticError, match=r"batch 43: RMSNorm inner product"):
        extension.reduce_partials(tmp_path, parts, tmp_path / "failed-full-rms")
    assert not (tmp_path / "failed-full-rms").exists()
    for name, idx in {"all": np.arange(d), "attention": [1], "mlp": [2, 3], "final_rmsnorm": [4, 5]}.items():
        r = reference.astype(float).mean((0, 1))[idx]
        for method, w in weights.items():
            vectors = np.einsum("vp,bpd->vbd", w, candidate.astype(float)[..., idx])
            vmean = vectors.mean(1)
            first, second = (x["sets"][name]["methods"][method] for x in results)
            cosine = np.mean(vmean @ r / (np.linalg.norm(vmean, axis=1) * np.linalg.norm(r)))
            assert first["cosine_of_mean"] == pytest.approx(cosine, abs=1e-6)
            assert first["raw_batch_error"] == pytest.approx(np.square(vectors - r).sum(2).mean(), rel=1e-6)
            assert len(first["per_batch"]) == 64
            assert first["per_batch"][17]["gradient_dot_reference"] == pytest.approx((vectors[:, 17] @ r).mean(),
                                                                                     abs=1e-7)
            for key in first["ci95"]:
                np.testing.assert_allclose(first["ci95"][key], second["ci95"][key], atol=1e-13)
            parallel = merged["sets"][name]["methods"][method]
            for key in first["ci95"]:
                np.testing.assert_allclose(parallel["ci95"][key], first["ci95"][key], atol=1e-7)
                np.testing.assert_allclose(parallel[key], first[key], atol=1e-7)
            for row, expected in zip(parallel["per_batch"], first["per_batch"], strict=True):
                np.testing.assert_allclose(list(row.values()), list(expected.values()), atol=1e-7)
