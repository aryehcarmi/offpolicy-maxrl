import importlib.util
import itertools
import json
from pathlib import Path
import re
from statistics import fmean
from types import SimpleNamespace

import pytest
import torch

from maxrl.lag_sort import SortPuzzle, exact_probability, make_splits
from tools.sorting_permutations.worker import assigned_puzzles, digest_json, rescore


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return ["ABC".index(text) + 1]

    def decode(self, ids):
        return "".join("~ABC"[i] if 0 <= i < 4 else f"<{i}>" for i in ids)

    def apply_chat_template(self, messages, **kwargs):
        values = tuple(map(int, re.findall(r"[A-C]:(\d+)", messages[0]["content"])))
        return list(values)


class Model(torch.nn.Module):
    def __init__(self, number_sensitive):
        super().__init__()
        self.register_parameter("unused", torch.nn.Parameter(torch.tensor(0.0)))
        self.number_sensitive = number_sensitive

    def forward(self, input_ids, **kwargs):
        weights = -input_ids[:, :3].float() if self.number_sensitive else torch.tensor([6., -4., 0.]).expand(len(input_ids), -1)
        logits = torch.zeros((*input_ids.shape, 4))
        logits[:, :, 1:4] = weights[:, None, :]
        return SimpleNamespace(logits=logits)


def test_nonuniform_number_blind_policy_averages_to_one_third_on_every_validation_set():
    panel = make_splits(3)["validation"]
    rows = rescore(Model(False), Tokenizer(), panel, batch_size=48)
    assert len(rows) == 128 and sum(len(r["probabilities"]) for r in rows) == 768
    for r in rows:
        assert max(r["probabilities"]) > .97
        assert fmean(r["probabilities"]) == pytest.approx(1 / 3, abs=1e-13)


def test_number_sensitive_policy_sees_all_six_value_assignments_and_matches_native_scorer():
    panel = [SortPuzzle((65, 33, 82)), SortPuzzle((42, 21, 95))]
    puzzles = assigned_puzzles(panel)
    assert [p.numbers for p in puzzles[:6]] == list(itertools.permutations((33, 65, 82)))
    model, tok = Model(True), Tokenizer()
    rows = rescore(model, tok, panel, batch_size=5)
    actual = [p for r in rows for p in r["probabilities"]]
    assert min(actual) > .99999
    assert actual == pytest.approx([exact_probability(model, tok, p) for p in puzzles], abs=1e-13)


def test_recognizes_only_native_final_checkpoint_and_pending(tmp_path, monkeypatch):
    from tools.sorting_permutations import worker
    monkeypatch.setitem(__import__("sys").modules, "worker", worker)
    path = Path(__file__).resolve().parents[1] / "tools/sorting_permutations/run.py"
    spec = importlib.util.spec_from_file_location("sorting_launcher", path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    manifest = {"arm":"C", "seed":201}
    key = digest_json(manifest)
    volume = SimpleNamespace()
    files = {}
    def read_file(k):
        if k not in files:
            raise FileNotFoundError(k)
        return [json.dumps(files[k]).encode()]
    volume.read_file = read_file
    assert launcher.final_binding(volume, "sort-201-C", manifest) is None
    prefix = "lag-window-v1/jobs/sort-201-C/"
    files[prefix+"complete.json"] = {"step":64, "manifest_key":key,
                                    "checkpoint_id":f"lag-window-v1/{key}/step-000064",
                                    "checkpoint":"steps/000064/checkpoint"}
    inventory = {"model.safetensors":"a"*64}
    files[prefix+"steps/000064/checkpoint-sha256.json"] = inventory
    assert launcher.final_binding(volume, "sort-201-C", manifest) == digest_json(inventory)
    files[prefix+"complete.json"]["step"] = 63
    with pytest.raises(ValueError, match="different checkpoint"):
        launcher.final_binding(volume, "sort-201-C", manifest)


def test_resume_skips_all_previously_scored_checkpoints(tmp_path, monkeypatch):
    import contextlib
    import sys
    from types import ModuleType
    from maxrl.lag_ops_worker import code_hash
    from tools.sorting_permutations import worker
    monkeypatch.setitem(sys.modules, "worker", worker)
    from tools.sorting_permutations import run as launcher

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("MODAL_PROFILE", "unset")
    release = tmp_path / "release"
    release.mkdir()
    for key in ("pyproject.toml", "uv.lock"):
        (release / key).touch()
    sha = code_hash(release)
    (tmp_path / "releases").mkdir()
    release.rename(tmp_path / "releases" / sha)
    def put(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    put(tmp_path / "kit.json", {"releases":{"modal":sha}})
    put(tmp_path / "workspace/controller/config.json", {"lanes":{"m3":{
        "provider":"modal","profile":"native","code_sha256":sha}}})
    key = ""
    for seed in range(201, 206):
        for arm in launcher.ARMS:
            manifest = {"arm":arm, "seed":seed}
            put(tmp_path / "workspace/manifests" / f"sort-{seed}-{arm}.json", manifest)
            if (seed, arm) == (201, "C"):
                key = digest_json(manifest)
    identity = f"lag-window-v1/{key}/step-000064"
    objects = {
        "jobs/sort-calibrate/calibration.json": {"length":3,"split_sha256":{"validation":"panel"}},
        "jobs/sort-201-C/complete.json": {"step":64,"manifest_key":key,"checkpoint_id":identity,
                                          "checkpoint":"steps/000064/checkpoint"},
        "jobs/sort-201-C/steps/000064/checkpoint-sha256.json": {"weight.bin":"f"*64},
    }
    launches = []
    results = [dict(puzzle_id=p.puzzle_id, sorted_values=sorted(p.numbers), probabilities=[1/3]*6)
               for p in make_splits(3)["validation"]]
    def spawn(payload):
        launches.append(payload["job"])
        result = dict(job=payload["job"], seed=201, arm="C", update=64, checkpoint_id=identity,
                      checkpoint_inventory_sha256=payload["inventory_sha"], assignments=768, rows=results,
                      validation_panel_sha256="panel", mean_exact_solve_probability=1/3)
        return SimpleNamespace(object_id="fake", get=lambda:result)
    def function(**args):
        assert args["gpu"] == "A10" and args["max_containers"] == 1
        assert args["volumes"] == {"/countdown":"read-only-mount"}
        return lambda _: SimpleNamespace(spawn=spawn)
    def read_file(k):
        rel = k.removeprefix("lag-window-v1/")
        if rel in objects:
            return [json.dumps(objects[rel]).encode()]
        assert rel.startswith("jobs/sort-") and rel.endswith("/complete.json")
        raise FileNotFoundError(k)
    volume = SimpleNamespace(object_id="vol", hydrate=lambda:None, read_file=read_file,
                             with_mount_options=lambda *, read_only:"read-only-mount" if read_only else "")
    modal = ModuleType("modal")
    def from_name(name, *, create_if_missing):
        assert name == "countdown-maxrl" and create_if_missing is False
        return volume
    modal.Volume = SimpleNamespace(from_name=from_name)
    modal.App = lambda _: SimpleNamespace(function=function, run=lambda **kw:contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setitem(sys.modules, "scripts.modal_countdown", SimpleNamespace(
        image=SimpleNamespace(add_local_file=lambda *_:"image")))
    out = tmp_path / "results"
    launcher.run(tmp_path, out, check_only=True)
    assert not launches
    launcher.run(tmp_path, out)
    launcher.run(tmp_path, out)
    assert launches == ["sort-201-C"]
    table = (out / "permutation-means.csv").read_text()
    assert table.count("scored") == 1 and table.count("pending") == 29
