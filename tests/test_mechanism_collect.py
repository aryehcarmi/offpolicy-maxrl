"""Mechanism-study shards, the GPU runner and shard loading, on CPU with a tiny model."""

import json

import numpy as np
import pytest

from maxrl import mechanism as mech
from maxrl import mechanism_collect as mc
from maxrl import mechanism_runner as runner
from maxrl.data import digest


def write_manifest(folder, sizes=(3, 4)):
    folder.mkdir(parents=True, exist_ok=True)
    info = {"version": 1, "panels": {}}
    for k, panel in enumerate(mech.PANELS):
        path = folder / f"{panel}.jsonl"
        with path.open("w") as f:
            for i in range(32):
                size = sizes[i % 2]
                numbers = [3] * size
                f.write(json.dumps({"puzzle_id": f"{panel}-{i}", "numbers": numbers,
                                    "target": 100 * k + i}) + "\n")
        info["panels"][panel] = {"file": path.name, "sha256": digest(path), "count": 32}
    (folder / "manifest.json").write_text(json.dumps(info))
    return folder / "manifest.json"


def test_shard_ids_cover_the_study():
    ids = mc.shard_ids()
    assert len(ids) == 32 and len(set(ids)) == 32
    assert ids[0] == "discovery-old_rate-0"
    assert mc.parse_shard("confirmation-target_rate-3") == ("confirmation", "target_rate", 3)
    for bad in ("discovery-old_rate-4", "discovery-oldrate-0", "test-old_rate-0", "discovery-0"):
        with pytest.raises(ValueError):
            mc.parse_shard(bad)
    assert sum(mech.POOLS.values()) * 64 == 98_304


def test_pinned_manifest_hash_is_read_from_the_launcher():
    assert mc.pinned_manifest_sha256() == (
        "abdb27fbeeefdae2c9f6cce441811af401e07937f9b6bd4693f8a5cabb556186")


def test_collect_shard_is_complete_and_never_overwritten(tiny, tmp_path):
    from maxrl.model import checkpoint_id, load_policy

    manifest = write_manifest(tmp_path / "data")
    model, tokenizer = load_policy(tiny, device="cpu")
    root = tmp_path / "root"
    kwargs = dict(manifest=manifest, checkpoint=checkpoint_id(tiny), commit="abc", gpu=None,
                  draws=4, microbatch=4, max_new_tokens=6)
    record = mc.collect_shard(root, "discovery-candidate-1", model, tokenizer, **kwargs)
    shard = root / "shards/discovery-candidate-1"
    assert sorted(p.name for p in shard.iterdir()) == ["responses.jsonl", "scores.npz", "shard.json"]
    assert record["puzzle_ids"] == [f"discovery-{i}" for i in range(8, 16)]
    assert record["commit"] == "abc" and record["elapsed_seconds"]["total"] > 0
    assert record["sha256"]["scores.npz"] == digest(shard / "scores.npz")
    with np.load(shard / "scores.npz") as z:
        assert z["rewards"].shape == (8, 4) and z["scores"].shape[:2] == (8, 4)
        assert np.abs(z["log_weights"]).max() < 1e-4  # same model rescored
    # Seeds are fixed by panel, pool and puzzle, and differ across pools.
    assert record["seeds"]["discovery-8"] == mc.puzzle_seed("discovery", "candidate", "discovery-8")
    assert mc.puzzle_seed("discovery", "reference", "discovery-8") != record["seeds"]["discovery-8"]

    before = {p.name: p.stat().st_mtime_ns for p in shard.iterdir()}
    assert mc.collect_shard(root, "discovery-candidate-1", model, tokenizer, **kwargs) is None
    assert before == {p.name: p.stat().st_mtime_ns for p in shard.iterdir()}
    with pytest.raises(ValueError):
        mc.collect_shard(root, "discovery-candidate-2", model, tokenizer,
                         expected_manifest_sha256="0" * 64, **kwargs)
    assert not (root / "shards/discovery-candidate-2").exists()
    assert [p.name for p in (root / "shards").iterdir()] == ["discovery-candidate-1"]


def test_runner_skips_retries_and_shuts_down(tmp_path, monkeypatch):
    manifest = write_manifest(tmp_path / "data")
    root = tmp_path / "root"
    calls, shutdowns = [], []
    monkeypatch.setattr(runner.subprocess, "run", lambda argv, check: shutdowns.append(argv))

    def collect(root, shard, *args, **kwargs):
        calls.append(shard)
        if shard == "discovery-target_rate-0" and calls.count(shard) == 1:
            raise RuntimeError("transient")
        if shard == "discovery-reference-0":
            raise RuntimeError("persistent")
        dest = mc.shard_dir(root, shard)
        dest.mkdir(parents=True)
        (dest / "shard.json").write_text("{}")
        return {"sha256": {"scores.npz": "x"}}

    loads = []
    loader = lambda: loads.append(1) or ("model", "tok", "ckpt", "A10G")  # noqa: E731
    mech.freeze_assignment(root, manifest)
    mc.shard_dir(root, "discovery-old_rate-1").mkdir(parents=True)
    (mc.shard_dir(root, "discovery-old_rate-1") / "shard.json").write_text("{}")
    shards = ["discovery-old_rate-0", "discovery-old_rate-1", "discovery-target_rate-0",
              "discovery-reference-0", "discovery-candidate-0"]
    status = runner.run(shards, root=root, manifest=manifest, loader=loader, collect=collect,
                        commit=("c0ffee", False), shutdown=("true",))
    assert status == 1
    assert calls == ["discovery-old_rate-0", "discovery-target_rate-0", "discovery-target_rate-0",
                     "discovery-reference-0", "discovery-reference-0"]
    assert loads == [1] and shutdowns == [["true"]]
    log = [json.loads(line) for line in (root / "runner-log.jsonl").read_text().splitlines()]
    events = [(e.get("shard"), e["event"]) for e in log]
    assert ("discovery-old_rate-1", "skipped_finished") in events
    assert events[-2:] == [("discovery-reference-0", "stopped_after_two_failures"), (None, "shutdown")]
    finished = [e for e in log if e["event"] == "finished"]
    assert all(e["gpu"] == "A10G" and e["commit"] == "c0ffee" for e in finished)
    assert json.loads((root / "assignment.json").read_text()) == json.loads(
        mech.assignment_text(manifest))

    # A clean list finishes, shuts down, and leaves finished shards alone.
    shutdowns.clear()
    assert runner.run(["discovery-old_rate-0", "discovery-candidate-0"], root=root,
                      manifest=manifest, loader=loader, collect=collect,
                      commit=("c0ffee", False), shutdown=("true",)) == 0
    assert shutdowns == [["true"]]


def test_runner_with_real_shards(tiny, tmp_path, monkeypatch):
    from maxrl.model import checkpoint_id, load_policy

    manifest = write_manifest(tmp_path / "data")
    root = tmp_path / "root"
    loader = lambda: (*load_policy(tiny, device="cpu"), checkpoint_id(tiny), None)  # noqa: E731
    status = runner.run(["confirmation-old_rate-3"], root=root, manifest=manifest, loader=loader,
                        commit=("c0ffee", False), shutdown=None,
                        collect_options=dict(draws=2, microbatch=2, max_new_tokens=4))
    assert status == 0 and mc.is_finished(root, "confirmation-old_rate-3")


def test_assignment_is_frozen_before_responses(tmp_path):
    manifest = write_manifest(tmp_path / "data")
    root = tmp_path / "root"
    (root / "shards/x").mkdir(parents=True)
    with pytest.raises(ValueError):
        mech.freeze_assignment(root, manifest)
    (root / "shards/x").rmdir()
    path = mech.freeze_assignment(root, manifest)
    frozen = json.loads(path.read_text())
    for panel in mech.PANELS:
        levels = list(frozen[panel].values())
        assert len(levels) == 32 and set(levels) == set(mech.RETENTION_LEVELS)
    assert mech.freeze_assignment(root, manifest) == path
    path.write_text("{}")
    with pytest.raises(ValueError):
        mech.freeze_assignment(root, manifest)


def fake_shards(root, manifest, dim=4, seed=0):
    """Write all 32 shards with synthetic arrays in the collected layout."""
    from maxrl.data import load_panel

    rng = np.random.default_rng(seed)
    for shard in mc.shard_ids():
        panel, pool, chunk = mc.parse_shard(shard)
        puzzles = load_panel(manifest, panel)[8 * chunk:8 * chunk + 8]
        draws = mech.POOLS[pool]
        rates = np.linspace(0.1, 0.6, 8)[:, None]
        rewards = (rng.random((8, draws)) < rates).astype(np.uint8)
        scores = (rng.normal(size=(8, draws, dim)) + 1) * rewards[..., None]
        dest = mc.shard_dir(root, shard)
        dest.mkdir(parents=True)
        (dest / "responses.jsonl").write_text("")
        np.savez(dest / "scores.npz", rewards=rewards, scores=scores.astype(np.float32),
                 log_weights=rng.normal(scale=1e-3, size=(8, draws)))
        record = {"puzzle_ids": [p.puzzle_id for p in puzzles],
                  "puzzles": [{"puzzle_id": p.puzzle_id, "numbers": p.numbers, "target": p.target}
                              for p in puzzles],
                  "sha256": {n: digest(dest / n) for n in ("responses.jsonl", "scores.npz")}}
        (dest / "shard.json").write_text(json.dumps(record))


def test_analyze_cli_on_loaded_shards(tmp_path, monkeypatch):
    manifest = write_manifest(tmp_path / "data")
    root = tmp_path / "root"
    mech.freeze_assignment(root, manifest)
    fake_shards(root, manifest)
    data = mech.load_panel_data(root, "discovery")
    assert data.pools["candidate"].scores.shape == (32, 512, 4)
    assert data.puzzle_ids == [f"discovery-{i}" for i in range(32)]
    check = mech.rescoring_check(data)
    assert check["reference"]["responses"] == 32 * 512 and check["old_rate"]["max_abs"] < 0.01

    out = tmp_path / "results/discovery"
    monkeypatch.setattr("sys.argv", ["mechanism", "analyze", "--root", str(root), "--panel",
                                     "discovery", "--out", str(out), "--bootstrap", "20"])
    mech.main()
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["columns"]) == {"column1", "column2"}
    assert summary["columns"]["column1"]["checks"]["identical"]
    assert (out / "frozen.json").is_file() and (out / "column2/leave-one-puzzle-out.csv").is_file()

    # Tampered scores are refused.
    shard = mc.shard_dir(root, "discovery-candidate-0")
    with np.load(shard / "scores.npz") as z:
        arrays = dict(z)
    arrays["rewards"][0, 0] ^= 1
    np.savez(shard / "scores.npz", **arrays)
    with pytest.raises(ValueError):
        mech.load_panel_data(root, "discovery")
