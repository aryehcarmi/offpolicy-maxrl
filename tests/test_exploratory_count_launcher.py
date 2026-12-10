import importlib
import json
from types import SimpleNamespace
import sys

import pytest

from tools.exploratory_count import launch, worker


def test_frozen_matrix_and_validation_only_inputs(tmp_path):
    launch.frozen_checkout(tmp_path)
    worker.validate_inputs(launch.REPO)
    assert "def accumulate_gradient(model, groups, method, score_batch):" in (
        tmp_path / "src/maxrl/train.py").read_text()
    assert (tmp_path / "configs/tune.json").read_bytes() == (launch.REPO / "configs/tune.json").read_bytes()
    assert set(worker.RATES.values()) == {1.5e-6, 2e-6}
    assert set(x for x in worker.CHECKSUMS if x.startswith("data/")) == {
        "data/train.jsonl", "data/manifest.json", "data/validation.jsonl"}
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "runs").exists()


def test_packaged_train_writes_validation_and_training_without_hard_links(tmp_path, monkeypatch):
    stage = tmp_path / "frozen_job"
    launch.frozen_checkout(stage)
    monkeypatch.syspath_prepend(str(tmp_path))
    # Load the package that will actually run on the Volume, not the host copy.
    train = importlib.import_module("frozen_job.src.maxrl.train")
    schema = importlib.import_module("frozen_job.src.maxrl.schema")
    row = schema.Response("p", [1], [2], [-0.3], [1], [0], 1, "checkpoint", "sample", "pool")
    monkeypatch.setattr(train, "load_policy", lambda *a, **kw: (train.torch.nn.Linear(1, 1), None))
    monkeypatch.setattr(train, "generate_groups", lambda *a, **kw: [[row]])
    monkeypatch.setattr(train, "update_policy", lambda *a: ({}, [0.0]))
    monkeypatch.setattr(train, "save_policy", lambda *a: None)

    def unsupported(*args):
        raise PermissionError("Volume does not support hard links")

    monkeypatch.setattr("os.link", unsupported)
    cfg = train.load_config(stage / "configs/tune.json", updates=1, lr=1e-6, prompts_per_step=1)
    out = tmp_path / "output"
    train.train(cfg, train.Runtime(device="cpu"), launch.REPO / "data/manifest.json", out)
    shards = sorted((out / "responses").glob("*.jsonl"))
    assert [p.name for p in shards] == ["train-000001.jsonl", "validation-000000.jsonl",
                                        "validation-000001.jsonl"]
    assert all(list(schema.read_responses(p)) == [row] for p in shards)
    with pytest.raises(FileExistsError):
        train.record_groups(shards[0], [[row]], exclusive_writer=True)
    with pytest.raises(PermissionError, match="hard links"):
        train.record_groups(tmp_path / "unclaimed.jsonl", [[row]])


def test_one_detached_submission_per_rate(tmp_path, monkeypatch):
    calls = []
    class Handle:
        def hydrate(self):
            return self
        def spawn(self, job):
            calls.append(job)
            return SimpleNamespace(object_id="fc-" + job)

    workspace = SimpleNamespace(hydrate=lambda: SimpleNamespace(name=launch.WORKSPACE))
    fake = SimpleNamespace(Workspace=SimpleNamespace(from_context=lambda:workspace),
                           Function=SimpleNamespace(from_name=lambda *args:Handle()))
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setenv("MODAL_PROFILE", launch.PROFILE)
    monkeypatch.setattr(launch, "RECEIPTS", tmp_path)
    monkeypatch.setattr(launch, "read_claim", lambda volume,job: None)
    for _ in range(2):
        launch.submit(None, None, None, "a"*64)
    assert calls == list(worker.RATES)
    for job in worker.RATES:
        receipt = json.loads((tmp_path / f"{job}.json").read_bytes())
        assert receipt["call_id"] == "fc-" + job and receipt["source_commit"] == worker.SOURCE


def test_worker_skips_existing_lifetime_claim_even_on_same_call(monkeypatch):
    fake = SimpleNamespace(current_function_call_id=lambda:"fc-prior")
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setattr(launch, "read_claim", lambda volume, job: {"call_id":"fc-prior"})
    assert launch.run_remote(next(iter(worker.RATES)), "abc", None, None) == {"already_claimed":"fc-prior"}


def test_incomplete_diagnostics_cannot_complete(tmp_path):
    events = [dict(step=i, split="validation") for i in range(0,97,16)]
    events += [dict(step=i, split="train") for i in range(1,97)]
    (tmp_path / "metrics.jsonl").write_text("\n".join(map(json.dumps, events)))
    d = tmp_path / "step-length.jsonl"
    d.write_text("\n".join(json.dumps({"step":i}) for i in range(1,96)))
    with pytest.raises(ValueError, match="Incomplete per-update"):
        worker.validate_output(tmp_path)
    d.write_text(d.read_text()+'\n{"step":96}\n')
    worker.validate_output(tmp_path)
