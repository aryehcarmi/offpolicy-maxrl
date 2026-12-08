import io
import json

import pytest

from scripts.lag_ops_relay import Relay, canonical, sha, write_once
from scripts.lag_portable_artifacts import Recipient, _manifest_hash


def identity(path, value):
    write_once(path, value if isinstance(value, bytes) else canonical(value))
    return sha(path)


def roots(tmp_path):
    hub = tmp_path / "host one" / "workspace"
    kit = tmp_path / "unrelated participant root"
    exchange = tmp_path / "private" / "lanes" / "a3"
    native = tmp_path / "participant cloud" / "study"
    cfg = {"root": str(exchange)}
    for root in (hub, kit):
        identity(root / "controller/config.json", {})
        identity(root / "inventory/sources.json", {})
    identity(kit / "controller/portable.json", {"lanes": ["a3"], "stores": {"a3": cfg}})
    identity(kit / "controller/relay.json", {"lanes": {"a3": {"kind": "disk", "root": str(native)}}})
    h = Relay(
        hub / "controller", {"workspace": str(hub), "lanes": {"a3": {"kind": "exchange", "store": cfg}}}
    )
    p = Recipient(kit / "controller/portable.json", "a3")
    return h, p, native


def submit_manifest(h, p, name):
    spec = {
        "task": "countdown",
        "arm": name,
        "seed": 101,
        "inputs": {
            "source_run": "/countdown/lag-window-v1/source/101/old/output/run.json",
            "parent_validation": "/countdown/lag-window-v1/jobs/cd-101-Fork/validation/000000.json",
        },
    }
    job = "cd-101-" + name
    for folder in (h.workspace, p.workspace):
        identity(folder / "manifests" / (job + ".json"), spec)
    return job, spec


def test_hub_handoff_install_and_native_f160_continuation(tmp_path, monkeypatch):
    from scripts import lag_ops_relay

    h, p, native = roots(tmp_path)
    monkeypatch.setattr(lag_ops_relay, "REPO", tmp_path / "split-repo")
    f, spec = submit_manifest(h, p, "F32")
    f160, _ = submit_manifest(h, p, "F160")
    files = {
        k: identity(h.path(k), v)
        for k, v in [
            ("source/101/old/output/run.json", {"id": "run"}),
            ("panels/countdown-final.json", {"panel": 256}),
            ("data/manifest.json", {"split": 623}),
            ("jobs/cd-101-Fork/validation/000000.json", {"step": 0}),
        ]
    }
    h.deliver(f, "a3", files)
    assert p.install(f)
    assert (native.parent / "data/manifest.json").is_file()
    assert json.loads((native / "ready/a3" / (f + ".json")).read_bytes())["files"] == files
    assert p.install(f)
    base = native / "jobs" / f
    mk = _manifest_hash(spec)
    identity(base / "manifest.json", spec)
    identity(base / "continuation-ready.json", {"manifest_key": mk, "step": 32, "checkpoint_id": "model32"})
    for step in range(1, 33):
        identity(
            base / f"steps/{step:06}/metrics.json",
            {"manifest_key": mk, "step": step, "checkpoint_id": f"model{step}"},
        )
    end = base / "steps/000032"
    weights = identity(end / "checkpoint/model.safetensors", b"weights32")
    marker = identity(end / "checkpoint/maxrl_checkpoint.json", {"checkpoint_id": "model32"})
    identity(end / "checkpoint-sha256.json", {"model.safetensors": weights, "maxrl_checkpoint.json": marker})
    # F160 has no upstream receipt of its own. Verify the published native state.
    assert p.install(f160)
    receipt = json.loads((native / "ready/a3" / (f160 + ".json")).read_bytes())
    assert receipt["files"]["jobs/" + f + "/steps/000032/checkpoint/model.safetensors"] == weights
    assert len([k for k in receipt["files"] if k.endswith("metrics.json")]) == 32
    p.export(f, False)
    hub = h.targets["a3"]
    buffer = io.BytesIO()
    hub.download(f"jobs/{f}/steps/000032/checkpoint/model.safetensors", buffer)
    assert buffer.getvalue() == b"weights32"
    with pytest.raises(FileNotFoundError):
        hub.download(f"jobs/{f}/sealed/test.json", io.BytesIO())


def test_endpoint_exports_require_hub_terminal_release_and_correct_checkpoint(tmp_path):
    h, p, native = roots(tmp_path)
    job, spec = submit_manifest(h, p, "Refresh-once")
    d = native / "jobs" / job
    mk = _manifest_hash(spec)
    identity(d / "manifest.json", spec)
    identity(d / "hardware.json", {"gpu": "g5"})
    identity(d / "complete.json", {"manifest_key": mk, "checkpoint_id": "live32", "step": 32})
    for step in range(1, 33):
        identity(d / f"steps/{step:06}/metrics.json", {"step": step, "manifest_key": mk})
    for step in range(0, 33, 8):
        identity(d / f"validation/{step:06}.json", {"step": step})
    identity(d / "sealed/test.json", {"step": 32, "rows": [{}] * 256, "checkpoint_id": "live32"})
    identity(d / "sealed/test.jsonl", b"sampled results\n")
    p.export(job, False)
    with pytest.raises(FileNotFoundError):
        p.export(job, True)
    release = {"seed_groups": 5}
    p.store.write_json("control/plan.json", release)
    p.store.write_json(
        "control/terminal.json", {"lane": "a3", "terminal": True, "plan_sha256": _manifest_hash(release)}
    )
    p.export(job, True)
    data = io.BytesIO()
    h.targets["a3"].download("jobs/" + job + "/sealed/test.jsonl", data)
    assert data.getvalue() == b"sampled results\n"


def test_artifacts_bound_to_seed_and_manifest_and_native_files(tmp_path):
    h, p, native = roots(tmp_path)
    job, spec = submit_manifest(h, p, "R2")
    key = "artifacts/inputs/ready/a3/" + job + ".json"
    p.store.write_json(
        key, {"job": job, "seed": 102, "lane": "a3", "manifest_sha256": _manifest_hash(spec), "files": {}}
    )
    with pytest.raises(ValueError, match="frozen job"):
        p.install(job)
    assert not (native / "ready").exists()


def test_terminal_paper_and_analysis_inputs_transfer_to_source_only_checkout(tmp_path, monkeypatch):
    from maxrl import lag_analysis
    from scripts.lag_portable_artifacts import fetch_analysis, publish_analysis

    hub, participant, _ = roots(tmp_path)
    controller = hub.root
    job, _ = submit_manifest(hub, participant, "R2")
    metrics = lag_analysis.REPO / "results/matrix/metrics.csv"
    base = "8c2cf18"
    (controller / "config.json").write_bytes(canonical({"base_commit": base}))
    identity(controller / "relay.json", hub.cfg)
    identity(controller / "selected.json", {"mode": "late", "jobs": [{"id": job}]})
    identity(
        controller / "state.json",
        {job: {"status": "complete", "lane": "a3", "attempt": 1, "local_secret": "excluded", "attempts": []}},
    )
    cfg = participant.root / "portable.json"
    out = participant.workspace / "study-results"
    with pytest.raises(ValueError, match="terminal frozen"):
        publish_analysis(controller)
    with pytest.raises(FileNotFoundError):
        fetch_analysis(cfg, "a3", out)
    identity(controller / "summary.json", {"mode": "late", "terminal": True})
    # The final collection binds the exact scientific inputs across all lanes.
    rows = [{"puzzle_id": str(i), "size": 3, "pass1": 0.25, "pass8": 0.5} for i in range(256)]
    result = {"step": 64, "rows": rows, "pass1": 0.25, "pass8": 0.5, "tokens": 321, "responses": 123}
    files = {
        name: identity(hub.workspace / name, data)
        for name, data in [
            (f"jobs/{job}/complete.json", {"manifest_key": "checked"}),
            (f"jobs/{job}/sealed/test.json", result),
            (f"jobs/{job}/validation/000064.json", result),
        ]
    }
    identity(
        hub.workspace / "result-receipts" / (job + ".final.json"),
        {"job": job, "lane": "a3", "terminal_collection": True, "files": files},
    )
    identity(
        hub.workspace / "paper/provenance.json",
        {"sealed_endpoints_read": True, "metrics_csv_sha256": sha(metrics)},
    )
    identity(hub.workspace / "paper/captions-and-findings.md", b"final figures\n")
    release = publish_analysis(controller)
    assert fetch_analysis(cfg, "a3", out) == release == publish_analysis(controller)
    assert fetch_analysis(cfg, "a3", out) == release
    assert json.loads((out / "controller/config.json").read_bytes()) == {"base_commit": base}
    assert "local_secret" not in (out / "controller/state.json").read_text()
    assert (out / "paper/captions-and-findings.md").read_bytes() == b"final figures\n"
    # Run the normal analysis against the fetched bundle in a release without Git.
    snapshot = tmp_path / "code"
    source = snapshot / "src/maxrl/lag_analysis.py"
    identity(source, (lag_analysis.REPO / "src/maxrl/lag_analysis.py").read_bytes())
    monkeypatch.setattr(lag_analysis, "REPO", snapshot)
    monkeypatch.setattr(lag_analysis, "render", lambda *args: None)
    paper = tmp_path / "reproduced"
    lag_analysis.export(paper, out / "historical/metrics.csv", out / "jobs", out / "controller", final=True)
    proof = json.loads((paper / "provenance.json").read_bytes())
    assert proof["study_base_commit"] == base
    assert proof["code"][0]["git_commit"] is None
    assert proof["code"][0]["sha256"] == sha(source)
    assert "0.25" in (paper / "test-by-seed.csv").read_text()
