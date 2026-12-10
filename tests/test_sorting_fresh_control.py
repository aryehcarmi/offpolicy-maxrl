import copy
from datetime import datetime, timezone

import pytest

from maxrl.lag_engine import RunManifest
from tools.sorting_fresh import control as c


def primary():
    reg = dict(lane="m3", account_fingerprint="workspace", status="verified", code_sha256="a" * 64,
               hourly_usd=1.2, credit_cap_usd=100, external_commitment_usd=0, slots=3)
    primary = {**reg, "requests": {}, "order": []}
    for seed in range(201, 206):
        for arm in c.ARMS:
            job = f"sort-{seed}-{arm}"
            spec = dict(arm=arm, seed=seed, base_commit="f"*40, lr=None, task="sorting", version=1,
                        inputs={"calibration": "/source/calibration.json", "tuning": "/source/jobs"})
            primary["requests"][job] = dict(job=job, manifest=spec, code_sha256=reg["code_sha256"],
                                            attempt=1, finish_by="2026-12-09T20:00:00-05:00",
                                            timeout_seconds=8640, hourly_usd=1.2)
            primary["order"].append(job)
    return primary, reg


def test_exact_addition_and_completion_barrier():
    plan, reg = primary()
    before = copy.deepcopy(plan)
    queue = c.queue_for(plan, reg)
    assert queue["label"] == "added Dec 7, exploratory"
    assert plan == before and len(queue["after_complete"]) == 12
    assert [r["job"] for r in queue["requests"]] == [c.job_id(s) for s in (201, 202, 203)]
    for req in queue["requests"]:
        spec = RunManifest(**req["manifest"])
        source = plan["requests"][f"sort-{spec.seed}-Fresh"]
        assert spec.arm == "Fresh" and spec.end == 64 and spec.validation_steps == c.STEPS
        assert req["manifest"]["inputs"] == {**source["manifest"]["inputs"],
                                              "rates": "/countdown/lag-window-v1/" + c.RATE_KEY}
        assert {**req, "job":source["job"], "manifest":source["manifest"]} == source
    status = {"lane":"m3", "jobs":{}, "billing":{"metered_usd":2}}
    for name in queue["after_complete"]:
        req = {**plan["requests"][name], "attempt":2}
        status["jobs"][name] = {"request":req, "state":{"status":"complete", "attempts":[
            {"status":"complete", "request_sha256":c.digest(req)}]}}
    row = status["jobs"]["sort-205-Oracle-shuffle"]["state"]
    row.update(status="running", heartbeat={"step":64})
    assert len(c.completed_parents(queue, status)) == 11
    row.update(status="complete")
    assert len(c.completed_parents(queue, status)) == 12
    now = datetime(2026, 12, 8, tzinfo=timezone.utc)
    def slots(registration, handles=None):
        return c.launch_capacity(plan, registration, status, handles or {}, {}, queue["requests"], now)
    assert slots(reg) == 3 and slots({**reg, "slots": 1}) == 1
    assert slots(reg, {c.job_id(201): "fc-1"}) == 2
    assert slots({**reg, "credit_cap_usd":5}) == 0
    row["attempts"][0]["request_sha256"] = "bad"
    with pytest.raises(ValueError, match="Completion receipt"):
        c.completed_parents(queue, status)


def test_validation_relay_and_plot_series(tmp_path, monkeypatch):
    import hashlib
    from maxrl.lag_data import MODEL_REVISION, stable_json
    from maxrl.lag_ops_worker import write_json
    from maxrl.lag_sort import make_splits
    from scripts import lag_sort_fresh_queue as hub, lag_sort_readout as plot
    from scripts.lag_portable_store import Store

    plan, reg = primary()
    store = Store({"root": str(tmp_path/"exchange")})
    monkeypatch.setattr(hub, "hub_store", lambda _:store)
    store.write_json("control/plan.json", plan)
    store.write_json("control/registration.json", reg)
    for seed in c.SEEDS:
        job = f"sort-{seed}-Fresh"
        write_json(tmp_path/f"manifests/{job}.json", plan["requests"][job]["manifest"])
    queue = hub.publish(tmp_path)
    assert hub.publish(tmp_path) == queue
    assert store.read_json("control/plan.json") == plan
    panel = make_splits(3)["validation"]
    write_json(tmp_path/"jobs/sort-calibrate/calibration.json", {"length":3, "split_sha256":{
        "validation": hashlib.sha256(stable_json([p.numbers for p in panel])).hexdigest()}})
    write_json(tmp_path/"controller/selected.json", {"jobs":[
        {"id":f"sort-{s}-Fresh","task":"sorting","arm":"Fresh","seed":s,"lr":None} for s in c.SEEDS]})
    assert not plot.collect(tmp_path)[1]
    req = queue["requests"][0]
    manifest = RunManifest(**req["manifest"])
    for step in (0, 16):
        p = .25 + step * .001
        rows = [dict(puzzle_id=k.puzzle_id,size=3,pass1=p,pass8=1-(1-p)**8) for k in panel]
        identity = f"lag-window-v1/{manifest.key}/step-{step:06}" if step else f"Qwen/Qwen3-0.6B@{MODEL_REVISION}"
        doc = dict(step=step,responses=256*step,checkpoint_id=identity,pass1=p,pass8=1-(1-p)**8,rows=rows)
        store.write_json(f"{c.OUTPUTS}/{req['job']}/validation/{step:06}.json", doc)
    store.write_json(f"{c.OUTPUTS}/{req['job']}/sealed/test.json", {"ignore":True})
    assert hub.sync(tmp_path) == 2 and hub.sync(tmp_path) == 0
    curves = plot.collect(tmp_path)[1]
    assert set(curves) == {(201,c.SERIES,0),(201,c.SERIES,16)}
    assert plot.learning_curve(curves, 201, c.SERIES, True)[0][:2] == [0,4096]
    assert not (tmp_path/"jobs"/req["job"]/"sealed").exists()


def test_packaged_consumer_waits_submits_and_resumes_without_duplicates(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from maxrl import lag_ops_worker
    from scripts.lag_portable_store import Store

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"tools/sorting_fresh"))
    from tools.sorting_fresh import run

    plan, reg = primary()
    reg["account_fingerprint"] = c.digest(["lag-window-v1","modal","test-workspace"])
    # Keep the fixture independent of the machine's wall clock.
    for req in plan["requests"].values():
        req["finish_by"] = "2099-01-01T00:00:00+00:00"
    queue = c.queue_for(plan, reg)
    ctl = tmp_path/"workspace/controller"
    work = tmp_path/"workspace"/c.ROOT
    work.mkdir(parents=True)
    save = lag_ops_worker.write_json
    cfg = {"root":str(tmp_path/"exchange")}
    store = Store(cfg)
    store.write_json("control/registration.json", reg)
    store.write_json("control/plan.json", plan)
    store.write_json(c.QUEUE, queue)
    save(ctl/"config.json", {"lanes":{"m3":{"provider":"modal","profile":"sorting",
                                             "code_sha256":reg["code_sha256"]}}})
    save(ctl/"portable.json", {"stores":{"m3":cfg}})
    save(ctl/"noon/m3.json", {"account":"test-workspace"})
    save(tmp_path/"kit.json", {"releases":{"modal":reg["code_sha256"]}})
    for s in c.SEEDS:
        save(tmp_path/f"workspace/manifests/sort-{s}-Fresh.json", plan["requests"][f"sort-{s}-Fresh"]["manifest"])
    monkeypatch.setattr(lag_ops_worker,"code_hash",lambda release:release.name)
    jobs = {}
    files = {c.RATE_KEY:c.RATES}
    ready = "sort-205-Oracle-shuffle"
    for name, identity in queue["after_complete"].items():
        req = plan["requests"][name]
        jobs[name] = {"request":req, "state":{"status":"complete" if name != ready else "running",
                      "attempts":[{"status":"complete","request_sha256":c.digest(req)}]}}
        files[f"jobs/{name}/complete.json"] = dict(step=64,manifest_key=identity,
                                                  checkpoint_id=f"lag-window-v1/{identity}/step-000064")
    status = {"jobs":jobs,"lane":"m3","billing":{"metered_usd":2}}
    store.write_json("control/lane-status.json",status)
    handles = {}
    submitted = []
    def read_file(key):
        key = key.removeprefix("lag-window-v1/")
        if key not in files:
            raise FileNotFoundError(key)
        return [json.dumps(files[key]).encode()]
    volume = SimpleNamespace(read_file=read_file, read_file_into_fileobj=lambda k,f:f.write(read_file(k)[0]))
    def spawn(req):
        assert jobs[ready]["state"]["status"] == "complete"
        name = req["job"]
        submitted.append(name)
        handles[name,1] = (c.digest(req),"fc-" + name)
        files[f"jobs/{name}/manifest.json"] = req["manifest"]
        for step in c.STEPS:
            files[f"jobs/{name}/validation/{step:06}.json"] = dict(step=step, checkpoint_id=
                f"lag-window-v1/{c.digest(req['manifest'])}/step-{step:06}")
        files[f"control/{name}/1/receipt.json"] = dict(request_sha256=c.digest(req),job=name,
                                                      status="complete",estimated_usd=.5)
        return SimpleNamespace(object_id=handles[name,1][1])
    worker = SimpleNamespace(with_options=lambda **kw:SimpleNamespace(spawn=spawn))
    def named(obj):
        return SimpleNamespace(from_name=lambda *a, **kw:obj)
    monkeypatch.setitem(sys.modules,"modal",SimpleNamespace(
        Volume=named(volume), Dict=named(handles), Function=named(worker),
        Client=SimpleNamespace(from_credentials=lambda *a:object()), exception=SimpleNamespace(ConnectionError=ConnectionError)))
    monkeypatch.setitem(sys.modules,"modal.config",SimpleNamespace(config=SimpleNamespace(get=lambda *a,**kw:"stub")))
    pauses = []
    def advance(seconds):
        assert seconds == 300 and len(pauses) < 2
        if not pauses:
            assert not submitted
            jobs[ready]["state"]["status"] = "complete"
            store.write_json("control/lane-status.json",status,immutable=False)
        pauses.append(seconds)
    monkeypatch.setattr(run.time,"sleep",advance)
    run.consume(tmp_path, work)
    run.consume(tmp_path, work)
    assert submitted == [c.job_id(s) for s in c.SEEDS]
    assert store.read_json(c.OUTPUTS + "/status.json")["validation_files"] == 15
