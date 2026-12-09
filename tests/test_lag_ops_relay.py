import hashlib
import json
from pathlib import Path

import pytest
from scripts import lag_ops_relay as relay


def put(path, value):
    if not isinstance(value, bytes):
        value = relay.canonical(value)
    relay.write_once(path, value)
    return relay.sha(path)


def test_per_seed_release_partial_parent_resume_and_authentication(tmp_path, monkeypatch):
    workspace = tmp_path / "work"
    root = workspace / "controller"
    disk = tmp_path / "source/v1"
    target = tmp_path / "target/v1"
    monkeypatch.setattr(relay, "REPO", tmp_path/"repo")
    data = relay.REPO / "data"
    entry = put(data/"test.jsonl", b"puzzle\n")
    splithash = put(data/"manifest.json", {"panels":{"test":{"file":"test.jsonl","sha256":entry}}})
    initial = workspace/"source/101/old"
    archive = {"attempt":"old", "run_id":"original", "attempt_sha256":put(initial/"attempt.json",{}),
               "split_sha256":splithash, "files":{"output/run.json":put(initial/"output/run.json", {}),
               "output/checkpoints/step-000064/model.safetensors":put(
               initial/"output/checkpoints/step-000064/model.safetensors",b"original")}}
    put(workspace/"inventory/sources.json",{"101":archive})
    put(workspace/"panels/countdown-final.json",{})
    cfg = {"workspace":str(workspace),"lanes":{"m1":{"kind":"disk","root":str(disk)},
                                            "a3":{"kind":"disk","root":str(target)}},
           "sources":{str(i): ("m1" if i==101 else "missing") for i in range(101,106)}}
    job = "cd-101-Fork"
    put(root/"state.json",{job:{"status":"running"}})
    prefix = disk/"jobs"/job
    manifest = {"task":"countdown","arm":"Fork","seed":101}
    put(workspace/"manifests"/(job+".json"),manifest)
    put(prefix/"manifest.json",manifest)
    weights = put(prefix/"parent/checkpoint/model.safetensors",b"new-weights")
    marker = put(prefix/"parent/checkpoint/maxrl_checkpoint.json",{"checkpoint_id":"p96"})
    put(prefix/"parent/checkpoint-sha256.json",{"model.safetensors":weights,"maxrl_checkpoint.json":marker})
    runner = relay.Relay(root,cfg)
    runner.tick()
    exported = workspace/"exports/jobs"/job/"parent/checkpoint/model.safetensors"
    assert exported.read_bytes() == b"new-weights"
    ready = root/"ready/a3/cd-101-F32.json"
    assert not ready.exists()
    put(prefix/"validation/000000.json",{"step":0,"checkpoint_id":"p96"})
    put(prefix/"complete.json",{"manifest_key":hashlib.sha256(relay.canonical(manifest).strip()).hexdigest(),
                                "step":0,"checkpoint_id":"p96"})
    runner.tick()
    release = json.loads(ready.read_bytes())
    assert release["files"]["jobs/cd-101-Fork/parent/checkpoint/model.safetensors"] == weights
    assert ready.read_bytes() == (target/"ready/a3/cd-101-F32.json").read_bytes()
    assert (target.parent/"data/test.jsonl").exists()
    assert not (root/"ready/a3/cd-101-R2.json").exists()
    assert not (root/"ready/a3/cd-102-F32.json").exists()
    assert not any("sealed" in key for key in release["files"])
    runner.tick()
    with pytest.raises(ValueError, match="digest mismatch"):
        runner.collect(runner.targets["m1"], "jobs/cd-101-Fork/parent/checkpoint/model.safetensors", "0"*64)


def test_paths_and_immutable_remote_copy(tmp_path):
    for bad in ("../x","/a","x/../y",""):
        with pytest.raises(ValueError):
            relay.key_path(bad)
    disk = relay.Disk({"root":tmp_path/"study"})
    source = tmp_path/"f"
    source.write_text("hello")
    digest = relay.sha(source)
    disk.upload("ready/x.json", source, digest)
    disk.upload("ready/x.json", source, digest)
    disk.path("ready/x.json").write_text("different")
    with pytest.raises(ValueError):
        disk.upload("ready/x.json", source, digest)


def test_aws_backfill_stages_the_assigned_pair_and_collects_from_actual_worker(tmp_path, monkeypatch):
    from dataclasses import asdict
    from maxrl import lag_ops as ops

    root = tmp_path / "controller"
    selected = {"mode": "late", "jobs": [asdict(j) for j in ops.graph("late") if j.lane != "a2"]}
    pair = ["cd-103-F32", "cd-103-R2"]
    put(root / "selected.json", selected)
    put(root / "aws-backfill.json", {
        "from_lane": "a2", "to_lane": "a1", "jobs": pair, "selection_sha256": ops.payload_hash(selected),
    })
    put(tmp_path / "inventory/sources.json", {})
    cfg = {"workspace": str(tmp_path),
           "sources": {str(i): "m2" for i in range(101, 106)},
           "lanes": {key: {"kind": "disk", "root": str(tmp_path / key)} for key in ("a1", "a2")}}
    runner = relay.Relay(root, cfg)
    runner.states[pair[0]] = {"status": "running", "lane": "a1"}
    def missing(endpoint, key):
        assert endpoint is runner.targets["a1"]
        raise FileNotFoundError(key)
    monkeypatch.setattr(runner, "collect", missing)
    assert runner.group(103, "continuation") is None
    delivered = {}
    monkeypatch.setattr(runner, "group", lambda seed, kind: {} if seed == 103 else None)
    monkeypatch.setattr(runner, "originals", lambda seed, fork=False: {})
    monkeypatch.setattr(runner, "deliver", lambda job, lane, files: delivered.update({job: lane}))
    runner.tick()
    assert [delivered[key] for key in pair] == ["a1", "a1"]
    assert delivered["cd-103-F160"] == delivered["cd-103-Refresh-once"] == "a2"


def test_final_collection_requires_frozen_terminal_plan(tmp_path):
    from maxrl.lag_ops_worker import payload_hash

    root = tmp_path / "controller"
    job = "cd-101-C"
    selected = {"mode":"late","jobs":[{"id":job,"lane":"m1"}]}
    done = {job:{"status":"complete","lane":"m1"}}
    assert not relay.can_unseal(root, done)
    put(root/"selected.json", selected)
    put(root/"summary.json", {"mode":"tonight","terminal":True})
    assert not relay.can_unseal(root,done)
    (root/"summary.json").write_bytes(relay.canonical({"mode":"late","terminal":True}))
    assert relay.can_unseal(root,done)
    assert not relay.can_unseal(root,{**done,"cd-102-C":{"status":"running","lane":"m2"}})
    assert not relay.can_unseal(root,{job:{"status":"submitted","lane":"m1"}})
    put(root / "capacity-additions/m3.json", {
        "lane": "m3", "selection_sha256": payload_hash(selected),
        "jobs": [{"id": "sort-calibrate", "lane": "m3"}],
    })
    assert not relay.can_unseal(root, done)
    assert relay.can_unseal(root, {**done, "sort-calibrate": {"status": "complete", "lane": "m3"}})


def test_result_sync_excludes_sealed_objects_until_all_jobs_terminal(tmp_path):
    workspace = tmp_path/"collected"
    root = workspace/"controller"
    disk = tmp_path/"source"/"v1"
    cfg = {"workspace":str(workspace),"lanes":{"m1":{"kind":"disk","root":str(disk)}},
           "sources":{"101":"m1"}}
    put(workspace/"inventory/sources.json",{})
    job = "cd-101-F32"
    manifest = {"task":"countdown","arm":"F32","seed":101,"inputs":{}}
    put(workspace/"manifests"/(job+".json"),manifest)
    put(root/"state.json",{job:{"status":"complete","lane":"m1"}})
    pref = disk/"jobs"/job
    put(pref/"manifest.json",manifest)
    put(pref/"hardware.json",{})
    mk = hashlib.sha256(relay.canonical(manifest).strip()).hexdigest()
    put(pref/"complete.json",{"manifest_key":mk,"checkpoint_id":"final"})
    for i in range(1,33):
        put(pref/f"steps/{i:06d}/metrics.json",{"manifest_key":mk,"step":i})
    for i in range(0,33,8):
        put(pref/f"validation/{i:06d}.json",{"step":i})
    runner=relay.Relay(root,cfg)
    relay.collect_results(runner,False)
    assert (workspace/"jobs"/job/"validation/000032.json").is_file()
    assert not (workspace/"jobs"/job/"sealed").exists()
    with pytest.raises(ValueError,match="terminal"):
        relay.collect_results(runner,True)
    put(pref/"sealed/test.json",{"step":32,"checkpoint_id":"final","rows":[{}]*256})
    put(pref/"sealed/test.jsonl",b"responses\n")
    put(root/"selected.json",{"jobs":[{"id":job}],"mode":"standard"})
    put(root/"summary.json",{"terminal":True,"mode":"standard"})
    relay.collect_results(runner,True)
    assert (workspace/"jobs"/job/"sealed/test.jsonl").read_bytes()==b"responses\n"
    assert (workspace/"result-receipts"/(job+".final.json")).exists()
