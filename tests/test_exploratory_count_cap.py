from contextlib import nullcontext
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from maxrl.estimators import coefficients
from tools.exploratory_count import cap_diagnostics, capped, launch


def parity_receipt():
    return dict(protocol="november-seed17-count-first-update-v1", result="passed",
                source=launch.SOURCE, trainer_commit=launch.TRAINER_COMMIT, workspace=launch.WORKSPACE,
                volume=capped.VOLUME, seed=17, method="count", lr=1e-6, optimizer_updates=1,
                validation_n=1024, training_n=256, gradient_norm=10.0, tooling_sha256="a"*64,
                staged_source_sha256="b"*64, sha256={"step-1": "c"*64})


def test_cap_statistics_match_actual_frozen_success_coefficients():
    logs = [math.log(.25), math.log(1), math.log(10), math.log(2), math.log(100)]
    rewards = [1, 1, 1, 1, 0]
    groups = [[SimpleNamespace(reward=r) for r in rewards]]
    row = cap_diagnostics.successful_weights(groups, logs, "count_cap")
    assert row["cap"] == 2.0 and row["successful_weights_clipped"] == 1
    for method, key in (("count", "raw"), ("count_cap", "used")):
        effective = coefficients(method, logs, rewards)[:4]
        stats = row["successful_weights_" + key]
        assert list(stats) == ["min", "mean", "median", "p99", "max", "ess"]
        assert list(stats.values()) == pytest.approx([
            effective.min(), effective.mean(), np.median(effective), np.quantile(effective, .99),
            effective.max(), effective.sum()**2 / (effective @ effective)])
        for k, v in row["successful_log_weights_" + key].items():
            assert math.exp(v) == pytest.approx(stats[k])
    overflow = cap_diagnostics.successful_weights([[SimpleNamespace(reward=1)]], [1000], "count_cap")
    assert overflow["successful_weights_raw"]["max"] is None
    assert overflow["successful_log_weights_raw"]["max"] == 1000
    assert overflow["successful_weights_used"]["max"] == 2
    empty = cap_diagnostics.successful_weights([[SimpleNamespace(reward=0)]], [1000], "count_cap")
    assert empty["successful_weights_used"]["ess"] == 0
    assert empty["successful_weights_raw"]["mean"] is None


def test_exact_gate_and_exclusive_method_allowlist(tmp_path):
    receipt = parity_receipt()
    capped.verify_gate(receipt, "a"*64, "b"*64)
    for bad in ({"result": "failed"}, {"trainer_commit": "wrong"}, {"seed": 18},
                {"training_n": 1}, {"optimizer_updates": 2}, {"sha256": {}},
                {"staged_source_sha256": "wrong"}, {"tooling_sha256": "wrong"},
                {"gradient_norm": float("nan")}):
        with pytest.raises(ValueError):
            capped.verify_gate({**receipt, **bad}, "a"*64, "b"*64)
    launch.frozen_checkout(tmp_path)
    sha = capped.staged_source_sha256(tmp_path)
    assert len(sha) == 64
    assert set(capped.RATES.values()) == {9e-6, 3e-6}
    assert not set(capped.RATES).intersection(launch.RATES)
    for job in launch.RATES:
        with pytest.raises(KeyError):
            capped.identity(job, "call", "a"*64, sha)


def test_retry_requires_positive_pre_update_infrastructure_evidence(tmp_path):
    failure = dict(target_step=0, phase="validation", type="OSError", message="[Errno 5] I/O error")
    assert capped.retryable(failure, tmp_path)
    for bad in ({"target_step": 1}, {"phase": "training_update"}, {"phase": "save_update_metrics"},
                {"type": "FloatingPointError"}, {"type": "ValueError"}, {"message":"unknown"},
                {"type": "WorkerExit", "phase": None}):
        assert not capped.retryable({**failure, **bad}, tmp_path)
    (tmp_path / "step-length.jsonl").write_text("{}\n")
    assert not capped.retryable(failure, tmp_path)


class MemoryVolume:
    def __init__(self):
        self.files = {}

    def read_file(self, key):
        if key not in self.files:
            raise FileNotFoundError(key)
        return [self.files[key]]

    def batch_upload(self, force):
        assert force is False
        return nullcontext(self)

    def put_file(self, stream, key):
        assert key not in self.files
        self.files[key] = stream.read()

    def reload(self):
        pass

    def commit(self):
        pass


class LifetimeClaims(dict):
    def put(self, key, value, skip_if_exists):
        assert skip_if_exists
        if key in self:
            return False
        self[key] = value
        return True


def test_submit_is_gated_and_resubmission_reuses_both_receipts(tmp_path, monkeypatch):
    launches = []
    get_workspace = lambda: SimpleNamespace(hydrate=lambda: SimpleNamespace(name=launch.WORKSPACE))
    volume = MemoryVolume()

    class Handle:
        def hydrate(self):
            return self

        def spawn(self, job, gate):
            assert gate == parity_receipt()
            launches.append(job)
            return SimpleNamespace(object_id="fc-" + job)

    class App:
        def __init__(self, name, tags):
            assert name == capped.APP

        def function(self, **options):
            assert options["retries"] == 0 and options["gpu"] == "A10"
            return lambda fn: fn

    modal = SimpleNamespace(App=App, Workspace=SimpleNamespace(from_context=get_workspace),
                            Volume=SimpleNamespace(from_name=lambda _: volume),
                            Function=SimpleNamespace(from_name=lambda *_: Handle()))
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setenv("MODAL_PROFILE", launch.PROFILE)
    monkeypatch.setattr(capped, "build_image", lambda _: None)
    monkeypatch.setattr(capped, "tooling_digest", lambda: "a"*64)
    monkeypatch.setattr(capped, "staged_source_sha256", lambda _: "b"*64)
    monkeypatch.setattr(capped, "RECEIPTS", tmp_path / "receipts")
    with pytest.raises(ValueError, match="parity receipt"):
        capped.submit(tmp_path, {**parity_receipt(), "result": "failed"})
    assert launches == []
    capped.submit(tmp_path, parity_receipt())
    capped.submit(tmp_path, parity_receipt())
    assert launches == list(capped.RATES)
    for job in capped.RATES:
        receipt = json.loads((capped.RECEIPTS / (job + ".json")).read_bytes())
        assert receipt["call_id"] == "fc-" + job and receipt["method"] == "count_cap"


@pytest.mark.parametrize("outcomes,expected", [
    (["transient", "ok"], "complete"),
    (["transient", "transient"], "failed"),
    (["numerical"], "failed"),
    (["after_update"], "failed"),
])
def test_claimed_trial_attempt_limit_and_preserved_evidence(tmp_path, monkeypatch, outcomes, expected):
    volume, claims = MemoryVolume(), LifetimeClaims()
    monkeypatch.setattr(launch, "MOUNT", tmp_path)
    monkeypatch.setattr(capped.subprocess, "check_output", lambda *a, **kw: "NVIDIA A10")
    attempts = []

    def popen(cmd, cwd):
        out = tmp_path / cmd[-1]
        attempts.append(out)
        outcome = outcomes[len(attempts)-1]
        out.mkdir()
        if outcome != "ok":
            failure = dict(target_step=0, phase="validation", type="TimeoutError", message="timed out")
            if outcome == "numerical":
                failure["type"] = "FloatingPointError"
            if outcome == "after_update":
                failure["target_step"] = 1
            (out / "failure.json").write_text(json.dumps(failure))
        rc = 0 if outcome == "ok" else 1
        return nullcontext(SimpleNamespace(poll=lambda: rc, returncode=rc))

    monkeypatch.setattr(capped.subprocess, "Popen", popen)
    job = next(iter(capped.RATES))
    args = [job, parity_receipt(), "a"*64, "b"*64, volume, claims]
    if expected == "failed":
        with pytest.raises(capped.subprocess.CalledProcessError):
            capped.run_remote(*args, "call-1")
    else:
        capped.run_remote(*args, "call-1")
    assert [p.parent.name for p in attempts] == [f"attempt-{i+1}" for i in range(len(outcomes))]
    base = tmp_path / capped.PREFIX / job
    status = json.loads((base/"status.json").read_text())
    assert (status["status"], status["attempt"], status["call_id"]) == (expected, len(outcomes), "call-1")
    assert capped.run_remote(*args, "duplicate") == {"already_claimed": "call-1"}
    assert len(attempts) == len(outcomes)
