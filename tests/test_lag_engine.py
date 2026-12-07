"""Numerical and resume checks for the common-fork lag-window experiment."""

import itertools
import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from maxrl.lag_engine import RunManifest, derangement, gradient_groups
from maxrl.mechanism import multiplier
from maxrl.schema import Response


def group(pid, pool, n=8, k=4):
    return [
        Response(pid, [1, 3], [3], [-1.6], [1], [0], int(i < k), "policy", f"{pool}/{pid}/{i}", pool)
        for i in range(n)
    ]


def test_group_availability_and_explicit_enumeration():
    assert multiplier(0, 0) == 1 and multiplier(0.4, 0.4) == 1
    assert multiplier(0.2, 0.05) == pytest.approx(0.62, abs=0.007)
    assert multiplier(0.05, 0.2) == pytest.approx(1.62, abs=0.01)
    # Bernoulli responses; successful sequence's gradient w.r.t. logit is 1-p.
    old, live = 0.13, 0.41
    count_mean = fresh_mean = 0.0
    for draws in itertools.product((0, 1), repeat=8):
        k = sum(draws)
        if k:
            fresh_mean += live**k * (1 - live) ** (8 - k) * (1 - live)
            count_mean += old**k * (1 - old) ** (8 - k) * live / old * (1 - live)
    assert multiplier(live, old) * count_mean == pytest.approx(fresh_mean)


def test_matched_assignment_and_spend_groups():
    candidates = [group(str(i), "candidate") for i in range(32)]
    old = [group(str(i), "old", 16, i % 16) for i in range(32)]
    new = [group(str(i), "current", 16, 16 - i % 16) for i in range(32)]
    for arm in ("M-match", "S-match"):
        _, specs, diag = gradient_groups(arm, candidates, seed=101, step=1, old=old, current=new)
        assert len(set(diag["assignment"])) == 32
        if arm == "S-match":
            assert all(i != j for i, j in enumerate(diag["assignment"]))
        assert np.array([w for _, w in specs]) == pytest.approx(
            np.array(diag["multipliers"])[diag["assignment"]]
        )
    groups, specs, _ = gradient_groups(
        "Spend-on-training", candidates, seed=101, step=1, old=old, current=new
    )
    assert len(groups) == 160 and set(map(len, groups)) == {8}
    assert [s[0] for s in specs[:5]] == ["count", "count", "count", "fresh", "fresh"]
    assert np.array_equal(derangement(32, 101, 1), derangement(32, 101, 1))
    with pytest.raises(ValueError, match="disjoint"):
        gradient_groups("M-match", candidates, seed=101, step=1, old=old, current=old)
    with pytest.raises(ValueError, match="Correction requires"):
        gradient_groups("M-match", candidates, seed=101, step=1)


def test_frozen_step_maps_and_tuning():
    common = dict(task="countdown", seed=101, base_commit="0" * 40, inputs={})
    assert [RunManifest(arm="R2", **common).batch_step(i) for i in (1, 2, 3, 4, 64)] == [97, 97, 98, 98, 128]
    assert RunManifest(arm="F160", **common).batch_step(33) == 129
    assert RunManifest(arm="Fork", **common).batch_step(1) == 65
    with pytest.raises(ValueError):
        RunManifest(arm="C", lr=0.1, **common)


def test_count_replay_and_matched_displacement(tiny):
    torch = pytest.importorskip("torch")
    from maxrl.lag_engine import apply_update
    from maxrl.model import load_policy, sequence_logprobs
    from maxrl.train import update_policy

    model, _ = load_policy(tiny, device="cpu")
    groups = [group("good", "c"), group("empty", "c", k=0)]
    with torch.no_grad():
        lp = sequence_logprobs(model, groups[0][:1]).item()
    groups = [[replace(r, sampler_logprobs=[lp]) for r in g] for g in groups]
    copies = [deepcopy(model) for _ in range(4)]
    baseline = update_policy(model, torch.optim.SGD(model.parameters(), lr=1e-3), groups, "count", 1)[0]
    saved = deepcopy(groups)
    initial = [p.detach().clone() for p in copies[0].parameters()]
    for replica, method in zip(copies[:3], ["count", "snis", "fresh"], strict=True):
        stats = apply_update(replica, groups, [(method, 1.0)] * 2, 1e-3)
        assert stats["gradient_norm"] == pytest.approx(baseline["gradient_norm"])
        assert stats["zero_success_frequency"] == 0.5
        for p, ref in zip(replica.parameters(), model.parameters(), strict=True):
            torch.testing.assert_close(p, ref, atol=1e-8, rtol=1e-7)
    actual = (
        sum(
            (p.detach().double() - q.double()).square().sum().item()
            for p, q in zip(model.parameters(), initial, strict=True)
        )
        ** 0.5
    )
    assert stats["realized_displacement"] == pytest.approx(actual)
    assert groups == saved and sequence_logprobs(model, groups[0][:1]).item() != lp
    matched = apply_update(
        copies[3], groups, [("count", 4.0)] * 2, 1e-3, target_length=stats["requested_displacement"]
    )
    assert matched["realized_displacement"] == pytest.approx(actual, rel=1e-6)
    empty = apply_update(model, [groups[1]], [("count", 1.0)], 1e-3, target_length=2.0)
    assert empty["zero_step"] and empty["realized_displacement"] == 0


def test_smoke_round_trip(tiny, tmp_path):
    from maxrl.data import Puzzle
    from maxrl.lag_engine_smoke import smoke
    from maxrl.model import checkpoint_id, load_policy
    from maxrl.rollout import sample_puzzle
    from maxrl.schema import write_responses

    model, tok = load_policy(tiny, device="cpu")
    rows = sample_puzzle(
        model,
        tok,
        Puzzle("x", [1, 2, 3], 6),
        8,
        checkpoint_id=checkpoint_id(tiny),
        pool="self",
        seed=31,
        max_new_tokens=4,
    )
    shard = tmp_path / "rows.jsonl"
    write_responses(shard, rows)
    result = smoke(tmp_path / "smoke", device="cpu", checkpoint=tiny, rows=shard)
    assert result["max_abs_self_log_ratio"] < 0.01 and result["score_after"] == result["restored_score"]
    assert list((tmp_path / "smoke").iterdir()) == [tmp_path / "smoke" / "smoke.json"]


def test_interruption_before_validation_resumes_exact_step_and_seals_once(tiny, tmp_path, monkeypatch):
    from dataclasses import asdict
    from pathlib import Path

    from maxrl.data import Puzzle
    from maxrl.lag_runtime import Worker, checkpoint_hashes, publish, run
    from maxrl.model import checkpoint_id, load_policy

    torch = pytest.importorskip("torch")

    # Run the complete file/checkpoint/evaluation path with a two-update offline fixture.
    parent = Path(tiny)
    identity = checkpoint_id(parent)
    publish(parent.parent / "checkpoint-sha256.json", checkpoint_hashes(parent))
    baseline = tmp_path / "baseline.json"
    publish(baseline, dict(step=0, checkpoint_id=identity, source_sampler_id="old", pass1=0.5))
    manifest = RunManifest(
        "countdown", "F32", 101, "0" * 40, dict(parent=str(parent), parent_validation=str(baseline))
    )
    manifest_path = tmp_path / "manifest.json"
    publish(manifest_path, asdict(manifest))
    monkeypatch.setattr(RunManifest, "end", property(lambda self: 2))
    monkeypatch.setattr(RunManifest, "validation_steps", property(lambda self: (0, 1, 2)))

    def init_task(w):
        w.sampler_id = "old"
        w.training = w.validation = w.test = [Puzzle("1-2-3=6", [1, 2, 3], 6)]
        w.order = {97: [0], 98: [0]}
        w.lr = 0.001

    def fixture_sample(self, model, tok, puzzles, n, identity, role, step):
        # Retain real forward/backward on tokenized trajectories, skip 377-token decoding.
        return [group(p.puzzle_id, role + str(step), n=n) for p in puzzles]

    monkeypatch.setattr(Worker, "init_task", init_task)
    monkeypatch.setattr(Worker, "group", fixture_sample)
    original = Worker.evaluate

    def interrupt_after_checkpoint(self, model, tok, step, panel):
        if step == 1:
            raise RuntimeError("simulated worker preemption")
        original(self, model, tok, step, panel)

    a, b = tmp_path / "a", tmp_path / "b"
    run(manifest_path, a, device="cpu")
    monkeypatch.setattr(Worker, "evaluate", interrupt_after_checkpoint)
    with pytest.raises(RuntimeError, match="preemption"):
        run(manifest_path, b, device="cpu")
    assert (b / "steps" / "000001" / "checkpoint").is_dir()
    monkeypatch.setattr(Worker, "evaluate", original)
    run(manifest_path, b, device="cpu")
    run(manifest_path, b, device="cpu")
    for directory in (a, b):
        assert {p.name for p in (directory / "validation").glob("*.json")} == {
            "000000.json",
            "000001.json",
            "000002.json",
        }
        assert json.loads((directory / "sealed" / "test.json").read_text())["responses"] == 16
        assert (
            json.loads((directory / "steps" / "000002" / "metrics.json").read_text())["optimizer_uses"] == 16
        )
    model_a, _ = load_policy(a / "steps" / "000002" / "checkpoint", device="cpu")
    model_b, _ = load_policy(b / "steps" / "000002" / "checkpoint", device="cpu")
    assert all(torch.equal(x, y) for x, y in zip(model_a.parameters(), model_b.parameters(), strict=True))
