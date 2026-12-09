from datetime import timedelta
from dataclasses import asdict

import pytest

from scripts import lag_portable_control as ctrl
from maxrl import lag_ops as ops
from maxrl.lag_ops_worker import payload_hash, write_json

SHA = "e" * 64
BASE = "b" * 40


def config(lane, store):
    return {
        "lane": lane,
        "provider": "exchange",
        "exchange": store,
        "slots": 0,
        "hourly_usd": 1.05,
        "code_sha256": SHA,
        "credit_cap_usd": 100.0,
        "external_commitment_usd": 0.0,
    }


def checked(lane):
    return {
        "lane": lane,
        "status": "verified",
        "slots": 1,
        "hourly_usd": 1.05,
        "credit_cap_usd": 100.0,
        "external_commitment_usd": 0.0,
        "profile": "private-local-profile",
        "account": "private-account",
        "code_sha256": SHA,
        "verified_at": ops.NOON.isoformat(),
    }


def test_offline_recipient_completes_continuation_and_releases_sealed_export(tmp_path, monkeypatch):
    lane = "a3"
    descriptor = {"root": str(tmp_path / "mail")}
    exchange = ctrl.store_for(descriptor)
    hub = tmp_path / "hub"
    recipient = tmp_path / "recipient"
    start = ops.NOON + timedelta(minutes=2)
    monkeypatch.setattr(ctrl, "now_utc", lambda: start)
    cfg = {"base_commit": BASE, "lanes": {lane: config(lane, descriptor)}, "bindings": {}}
    jobs = [j for j in ops.graph("standard") if j.id in ("cd-101-F32", "cd-101-F160")]
    selected = {"mode": "standard", "at": start.isoformat(), "jobs": [asdict(j) for j in jobs]}
    write_json(hub / "selected.json", selected)
    for j in jobs:
        m = dict(task=j.task, arm=j.arm, seed=j.seed, base_commit=BASE, lr=None, inputs={})
        path = hub / (j.id + ".json")
        write_json(path, m)
        cfg["bindings"][j.id] = {
            "path": str(path),
            "sha256": payload_hash(m),
            "requires_transfer": [str(hub / "not-needed-to-freeze")],
        }

    local = {
        "provider": "aws",
        "code_sha256": SHA,
        "slots": 1,
        "hourly_usd": 1.05,
        "credit_cap_usd": 100.0,
        "profile": "private-local-profile",
    }
    launches = []

    def dispatch(action, lane_cfg, request_file):
        assert lane_cfg is local
        r = ops.read_json(request_file)
        if action == "submit":
            launches.append(r["job"])
            return {"handle": r["job"] + "-instance"}
        return {
            "handle": r["job"] + "-instance",
            "receipt": {
                "job": r["job"],
                "attempt": 1,
                "status": "complete",
                "request_sha256": payload_hash(r),
                "estimated_usd": 0.01,
            },
        }

    monkeypatch.setattr(ops, "adapter", dispatch)

    def transfer(root, which, work, states):
        for key, kind, final in work:
            path = (
                ctrl.install_receipt(root, which, key)
                if kind == "install"
                else ctrl.export_receipt(root, which, key, final)
            )
            write_json(path, {"job": key, "phase": states.get(key, {}).get("status")})

    monkeypatch.setattr(ctrl, "trigger_transfer", transfer)

    def recipient_tick():
        st = ops.read_json(recipient / "state.json", {})
        return ctrl.run_lane(recipient, lane, local, exchange, checked(lane), st, start)

    recipient_tick()
    hub_state = {}
    assert ctrl.sync_hub(hub, cfg, hub_state) == []
    reg = exchange.read_json("control/registration.json")
    assert "profile" not in reg and "account" not in reg and cfg["lanes"][lane]["slots"] == 1
    spans = {j.id: (start, start + timedelta(minutes=5)) for j in jobs}
    assert ctrl.publish_plans(hub, cfg, {"smoke": {"status": "complete"}}, jobs, {"spans": spans}) == []
    # No additional central ticks, cloud credential handoff, or per-job launch commands.
    for _ in range(8):
        recipient_tick()
    assert launches == ["cd-101-F32", "cd-101-F160"]
    assert not exchange.list_keys("control/requests/")
    assert not exchange.list_keys("control/final-export")
    assert ctrl.sync_hub(hub, cfg, hub_state) == []
    assert all(hub_state[j.id]["status"] == "complete" for j in jobs)
    assert ctrl.final_releases(cfg, jobs) == [lane]
    recipient_tick()
    assert recipient_tick()
    assert ctrl.final_releases(cfg, jobs) == []


def test_early_release_carries_into_frozen_plan_without_a_second_worker(tmp_path, monkeypatch):
    lane = "m3"
    descriptor = {"root": str(tmp_path / "mail")}
    store = ctrl.store_for(descriptor)
    desc = {**config(lane, descriptor), "slots": 1}
    job = next(j for j in ops.graph("late", sorting=3) if j.id == "sort-calibrate")
    root = tmp_path / "hub"
    recipient = tmp_path / "recipient"
    manifest = {
        "task": job.task,
        "arm": job.arm,
        "seed": job.seed,
        "base_commit": BASE,
        "lr": None,
        "inputs": {},
    }
    path = root / "early.json"
    req = {
        "job": job.id,
        "attempt": 1,
        "code_sha256": SHA,
        "hourly_usd": 1.05,
        "timeout_seconds": 3200,
        "finish_by": ops.CUTOFF.isoformat(),
        "manifest": manifest,
    }
    write_json(path, req)
    assert ctrl.remote_adapter("submit", desc, path) == ctrl.remote_adapter("submit", desc, path)
    assert ctrl.remote_adapter("status", desc, path) == {}
    write_json(path, {**req, "timeout_seconds": 3201})
    with pytest.raises((ValueError, FileExistsError)):
        ctrl.remote_adapter("submit", desc, path)
    local = {**desc, "provider": "modal"}
    clock = ops.NOON - timedelta(hours=3)
    approval = {**checked(lane), "verified_at": clock.isoformat()}
    monkeypatch.setattr(ctrl, "now_utc", lambda: clock)
    staged, launches = [], []
    monkeypatch.setattr(ctrl, "trigger_transfer", lambda root, lane, jobs, states: staged.extend(jobs))

    def native(action, lane_cfg, request_path):
        assert ops.read_json(request_path) == req
        if action == "submit":
            launches.append(job.id)
        return {"handle": "gpu-1"}

    monkeypatch.setattr(ops, "adapter", native)
    state = {}
    ctrl.run_lane(recipient, lane, local, store, approval, state, clock)
    assert not launches and (job.id, "install", False) in staged
    write_json(ctrl.install_receipt(recipient, lane, job.id), {})
    ctrl.run_lane(recipient, lane, local, store, {**approval, "external_commitment_usd": 100}, state, clock)
    assert not launches
    ctrl.run_lane(recipient, lane, local, store, approval, state, clock)
    assert launches == [job.id] and state[job.id]["status"] == "submitted"
    # The hub can recover the exactly authorized request from its private exchange.
    manifest_path = root / "manifest.json"
    write_json(manifest_path, manifest)
    cfg = {
        "base_commit": BASE,
        "lanes": {lane: desc},
        "bindings": {job.id: {"path": str(manifest_path), "sha256": payload_hash(manifest)}},
    }
    assert ctrl.sync_hub(root, cfg, {}) == []
    assert ops.read_json(root / "requests" / (job.id + ".1.json")) == req
    write_json(root / "selected.json", {"mode": "late", "at": clock.isoformat(), "jobs": [asdict(job)]})
    spans = {job.id: (clock, clock + timedelta(hours=1))}
    assert ctrl.publish_plans(root, cfg, {"smoke": {"status": "complete"}}, [job], {"spans": spans}) == []
    assert store.read_json("control/plan.json")["requests"][job.id] == req
    for _ in range(2):
        ctrl.run_lane(recipient, lane, local, store, approval, state, clock)
    assert launches == [job.id]


def test_recipient_capacity_deferral_reuses_request_on_next_eligible_tick(tmp_path, monkeypatch):
    lane = "a3"
    store = ctrl.store_for({"root": str(tmp_path / "mail")})
    local = {**config(lane, store.config), "slots": 1, "provider": "aws"}
    clock = ops.NOON
    calls = []
    manifests = {}
    recipient = tmp_path / "recipient"
    for key in ("cd-101-F32", "cd-101-R2"):
        job = next(j for j in ops.graph("late") if j.id == key)
        manifest = dict(task=job.task, arm=job.arm, seed=job.seed, base_commit=BASE, lr=None, inputs={})
        manifest_path = tmp_path / (key + ".json")
        write_json(manifest_path, manifest)
        manifests[key] = {"path": str(manifest_path), "sha256": payload_hash(manifest)}
        req = dict(job=key, attempt=1, code_sha256=SHA, hourly_usd=1.05, timeout_seconds=3600,
                   finish_by=ops.CUTOFF.isoformat(), manifest=manifest)
        store.write_json(ctrl.request_key(req), req, immutable=True)
        write_json(ctrl.install_receipt(recipient, lane, key), {})

    def submit(action, cfg, path):
        assert action == "submit"
        calls.append(ops.read_json(path))
        return {"deferred": "InsufficientInstanceCapacity"} if len(calls) == 1 else {"handle": "i-1"}

    monkeypatch.setattr(ops, "adapter", submit)
    monkeypatch.setattr(ctrl, "trigger_transfer", lambda *args: None)
    monkeypatch.setattr(ctrl, "now_utc", lambda: clock)
    states = {}
    for minute in (0, 5):
        ctrl.run_lane(recipient, lane, local, store, checked(lane), states, clock + timedelta(minutes=minute))
        assert len(calls) == 1 and len(states) == 1
        deferred = states[calls[0]["job"]]
        assert deferred["status"] == "pending" and deferred.get("accounted_usd", 0) == 0
        assert "handle" not in deferred and "reserved_until" not in deferred
    hub_states = {}
    hub_cfg = {"lanes": {lane: config(lane, store.config)}, "bindings": manifests, "base_commit": BASE}
    assert ctrl.sync_hub(tmp_path / "hub", hub_cfg, hub_states) == []
    assert hub_states[calls[0]["job"]]["remote_authorized"]
    assert hub_states[calls[0]["job"]]["deferred_timeout_seconds"] == 3600
    ctrl.run_lane(recipient, lane, local, store, checked(lane), states, clock + timedelta(minutes=10))
    assert len(calls) == 2 and calls[0] == calls[1]
    assert states[calls[0]["job"]]["status"] == "submitted"


def test_recipient_capacity_refusal_on_ambiguous_replay_keeps_original_reservation(tmp_path, monkeypatch):
    clock = ops.NOON
    state = {"status": "submitting", "lane": "a3", "attempt": 2,
             "started_at": clock.isoformat(), "reserved_until": (clock + timedelta(hours=1)).isoformat()}
    states = {"cd-101-F32": state}
    calls = []

    def adapter(action, cfg, path):
        calls.append(action)
        return {"deferred": "VcpuLimitExceeded"} if action == "submit" else {}

    monkeypatch.setattr(ops, "adapter", adapter)
    ctrl.reconcile_native(tmp_path, clock, states, {"provider": "aws"}, "a3")
    assert calls == ["status", "submit", "status"]
    assert state["status"] == "submitting" and "reserved_until" in state and "quota_retry_at" not in state


def test_optional_explicit_release_requires_frozen_selection(tmp_path, monkeypatch):
    lane = "a3"
    desc = {**config(lane, {"root": str(tmp_path / "mail")}), "slots": 1}
    store = ctrl.store_for(desc["exchange"])
    job = next(j for j in ops.graph("upgrade") if j.id == "cd-101-F160")
    req = {
        "job": job.id,
        "attempt": 1,
        "code_sha256": SHA,
        "hourly_usd": 1.05,
        "timeout_seconds": 1800,
        "finish_by": ops.CUTOFF.isoformat(),
        "manifest": {"task": job.task, "arm": job.arm, "seed": job.seed},
    }
    path = tmp_path / "optional.json"
    write_json(path, req)
    with pytest.raises(ValueError, match="protected"):
        ctrl.remote_adapter("submit", desc, path)
    # A misplaced optional request also fails closed at the worker.
    ctrl.send(store, ctrl.request_key(req), req, immutable=True)
    monkeypatch.setattr(ops, "adapter", lambda *a: pytest.fail("launched before plan selection"))
    with pytest.raises(ValueError, match="protected"):
        ctrl.run_lane(tmp_path, lane, desc, store, checked(lane), {}, ops.NOON - timedelta(hours=1))


def test_reject_foreign_lane_release_and_registration_drift(tmp_path):
    rec = checked("a3")
    with pytest.raises(ValueError, match="capacity"):
        ctrl.validate_registration("a3", {"code_sha256": SHA}, {**rec, "slots": 3})
    with pytest.raises(ValueError, match="release"):
        ctrl.validate_registration("a3", {"code_sha256": "different"}, rec)
    req = {
        "job": "cd-105-Fork",
        "attempt": 1,
        "code_sha256": SHA,
        "hourly_usd": 1.05,
        "timeout_seconds": 360,
        "finish_by": ops.CUTOFF.isoformat(),
        "manifest": {"task": "countdown", "arm": "Fork", "seed": 105},
    }
    with pytest.raises(ValueError, match="identity"):
        ctrl.safe_request("a3", req)


def test_missing_registration_never_starts_queued_training(tmp_path, monkeypatch):
    lane = "m3"
    store = ctrl.store_for({"root": str(tmp_path / "mail")})
    monkeypatch.setattr(ops, "adapter", lambda *a: pytest.fail("unregistered worker launched"))
    monkeypatch.setattr(
        ctrl, "trigger_transfer", lambda *a: pytest.fail("unregistered worker started staging")
    )
    assert not ctrl.run_lane(tmp_path, lane, {"provider": "modal", "slots": 3}, store, None, {}, ops.NOON)
    assert not (tmp_path / "state.json").exists()


def test_owner_invitation_failure_leaves_dispatch_and_relay_running(tmp_path, monkeypatch):
    from scripts import lag_ops_timer as timer
    import subprocess

    config = {
        "relay": True,
        "portable_enrollment": {"config": "/private/a1.json", "state_dir": "/private/approvals"},
    }
    write_json(tmp_path / "config.json", config)
    events = []

    def tick(root, cfg, dispatch):
        events.append("dispatch")
        return {"terminal": False, "exceptions": []}

    def run(cmd, **kw):
        if "poll" in cmd:
            assert cmd[-4:] == ["--config", "/private/a1.json", "--state-dir", "/private/approvals"]
            assert kw["stdout"] == subprocess.DEVNULL and kw["stderr"] == subprocess.DEVNULL
            events.append("enrollment")
            raise subprocess.CalledProcessError(1, cmd)
        events.append(cmd[0])

    monkeypatch.setattr(timer, "tick", tick)
    monkeypatch.setattr(timer, "register", lambda *a: "gui/relay")
    monkeypatch.setattr(timer.subprocess, "run", run)
    timer.supervise(tmp_path)
    assert events[:3] == ["dispatch", "launchctl", "enrollment"]
    assert ops.read_json(tmp_path / "summary.json")["exceptions"] == [
        "Owner enrollment poll failed (CalledProcessError)"
    ]


def test_missing_recipient_has_zero_slots_and_excluded_lane_can_exit(tmp_path, monkeypatch):
    store_cfg = {"root": str(tmp_path / "mail")}
    hub = tmp_path / "hub"
    cfg = {"lanes": {"a3": config("a3", store_cfg)}}
    cfg["lanes"]["a3"]["slots"] = 2
    assert ctrl.sync_hub(hub, cfg, {}) == []
    assert cfg["lanes"]["a3"]["slots"] == 0
    write_json(hub / "selected.json", {"mode": "late", "jobs": [], "at": ops.NOON.isoformat()})
    assert ctrl.publish_plans(hub, cfg, {}, [], {"spans": {}}) == []
    store = ctrl.store_for(store_cfg)
    assert store.read_json("control/plan.json")["order"] == []
    assert ctrl.run_lane(tmp_path / "recipient", "a3", {"provider": "aws"}, store, None, {}, ops.NOON)


def test_pre_noon_capacity_addition_replaces_only_the_empty_allocation(tmp_path, monkeypatch):
    lane = "m3"
    root = tmp_path / "hub"
    recipient = tmp_path / "kit"
    desc = {"root": str(tmp_path / "mail")}
    store = ctrl.store_for(desc)
    cfg = {"base_commit": BASE, "lanes": {lane: config(lane, desc)}, "bindings": {}}
    original = {"mode": "late", "jobs": [], "at": (ops.NOON - timedelta(hours=1)).isoformat()}
    write_json(root / "selected.json", original)
    assert ctrl.publish_plans(root, cfg, {}, [], {"spans": {}}) == []
    empty = store.read_json("control/plan.json")

    job = next(j for j in ops.graph("late") if j.id == "sort-calibrate")
    manifest = dict(task=job.task, arm=job.arm, seed=job.seed, base_commit=BASE, inputs={})
    manifest_path = root / "calibrate.json"
    write_json(manifest_path, manifest)
    cfg["bindings"][job.id] = {"path": str(manifest_path), "sha256": payload_hash(manifest)}
    cfg["lanes"][lane]["slots"] = 1
    verified = ops.NOON - timedelta(minutes=15)
    spans = {"spans": {job.id: (verified, verified + timedelta(hours=2))}}
    states = {"smoke": {"status": "complete"}}
    assert ctrl.publish_plans(root, cfg, states, [job], spans)
    assert store.read_json("control/plan.json") == empty
    write_json(root / "capacity-additions" / (lane + ".json"), {
        "lane": lane, "selection_sha256": payload_hash(original),
        "verified_at": verified.isoformat(), "jobs": [asdict(job)],
    })
    assert ctrl.publish_plans(root, cfg, states, [job], spans) == []
    assert store.read_json(f"control/plan-history/{payload_hash(empty)}.json") == empty
    plan = store.read_json("control/plan.json")
    assert plan["order"] == [job.id] and plan["slots"] == 1
    assert ctrl.publish_plans(root, cfg, states, [job], spans) == []
    assert ctrl.publish_plans(root, cfg, {}, [], {"spans": {}})
    assert store.read_json("control/plan.json") == plan

    launches = []
    def submit(action, native, req):
        if action == "submit":
            launches.append(ops.read_json(req)["job"])
        return {"handle": "modal-worker"}

    monkeypatch.setattr(ops, "adapter", submit)
    monkeypatch.setattr(ctrl, "trigger_transfer", lambda *a: None)
    write_json(ctrl.install_receipt(recipient, lane, job.id), {})
    native = {**cfg["lanes"][lane], "provider": "modal"}
    state = {}
    for _ in range(2):
        ctrl.run_lane(recipient, lane, native, store, checked(lane), state, verified)
    assert launches == [job.id]


def test_late_aws_capacity_releases_only_approved_funded_pairs(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    lane = "a3"
    mail = {"root": str(tmp_path / "exchange")}
    cfg = {"base_commit": BASE, "lanes": {lane: config(lane, mail)}, "bindings": {}}
    store = ctrl.store_for(mail)
    clock = ops.NOON + timedelta(hours=2)
    monkeypatch.setattr(ctrl, "now_utc", lambda: clock)
    first, second = ops.LATE_A3_PAIRS
    ordered = list(first + second)
    jobs = ops.graph("late")
    original = [j for j in jobs if j.id in ("smoke", "cd-101-Fork", "cd-102-Fork")]
    states = {j.id: {"status": "complete", "lane": j.lane} for j in original}
    frozen = {"mode": "late", "jobs": [asdict(j) for j in original], "at": ops.NOON.isoformat()}
    write_json(root / "selected.json", frozen)
    assert ctrl.publish_plans(root, cfg, states, original, {"spans": {}}) == []
    empty = store.read_json("control/plan.json")
    for j in jobs:
        if j.id in ordered:
            data = dict(task=j.task, arm=j.arm, seed=j.seed, base_commit=BASE, inputs={})
            path = root / (j.id + ".json")
            write_json(path, data)
            cfg["bindings"][j.id] = {"path": str(path), "sha256": payload_hash(data)}

    def selection(dispatch=False):
        return ops.select_queue(root, cfg["lanes"], states, clock, dispatch=dispatch)[1:3]

    receipt = ctrl.registration(lane, cfg["lanes"][lane], {
        **checked(lane), "slots": 2, "verified_at": clock.isoformat(),
    })
    receipt["seen_at"] = clock.isoformat()
    approval = {
        "lane": lane, "jobs": ordered, "selection_sha256": payload_hash(frozen),
        "account_fingerprint": receipt["account_fingerprint"],
    }
    path = root / "late-admission/a3.json"
    store.write_json("control/registration.json", receipt, immutable=False)
    assert ctrl.sync_hub(root, cfg, states) == []
    assert [j.id for j in selection()[0]] == [j.id for j in original]
    write_json(path, {**approval, "account_fingerprint": "different-account"})
    assert [j.id for j in selection()[0]] == [j.id for j in original]
    write_json(path, approval)
    write_json(root / "noon/a3.json", {**receipt, "verified_at": (clock - timedelta(hours=1)).isoformat()})
    assert [j.id for j in selection()[0]] == [j.id for j in original]
    assert ctrl.sync_hub(root, cfg, states) == []
    cfg["lanes"][lane]["credit_cap_usd"] = 16
    assert [j.id for j in selection()[0] if j.lane == lane] == list(first)
    assert ctrl.sync_hub(root, cfg, states) == []
    planned, schedule = selection(dispatch=True)
    assert [j.id for j in planned if j.lane == lane] == ordered
    assert payload_hash(ops.read_json(root / "selected.json")) == payload_hash(frozen)
    assert any("first verified after" in m for m in ops.noon_exceptions(root, cfg["lanes"], states, clock))
    # A registration that changed after the scheduler's read cannot authorize publication.
    store.write_json("control/registration.json", {**receipt, "slots": 0, "status": "unavailable"}, immutable=False)
    assert ctrl.publish_plans(root, cfg, states, planned, schedule)
    assert store.read_json("control/plan.json") == empty
    store.write_json("control/registration.json", {**receipt, "credit_cap_usd": 12}, immutable=False)
    assert ctrl.publish_plans(root, cfg, states, planned, schedule)
    assert store.read_json("control/plan.json") == empty
    store.write_json("control/registration.json", receipt, immutable=False)
    beyond_cutoff = dict(schedule, spans={**schedule["spans"], ordered[-1]: (clock, ops.CUTOFF + timedelta(seconds=1))})
    assert ctrl.publish_plans(root, cfg, states, planned, beyond_cutoff)
    assert store.read_json("control/plan.json") == empty
    assert ctrl.publish_plans(root, cfg, states, planned, schedule) == []
    sent = store.read_json("control/plan.json")
    assert sent["order"] == ordered and sent["slots"] == 2
    assert sent["verified_dependencies"] == ["cd-101-Fork", "cd-102-Fork"]
    assert store.read_json(f"control/plan-history/{payload_hash(empty)}.json") == empty
    assert ctrl.publish_plans(root, cfg, states, planned, schedule) == []
    assert store.read_json("control/plan.json") == sent


def test_hub_tick_publishes_queue_without_invoking_remote_worker_accounts(tmp_path, monkeypatch):
    from maxrl import lag_ops_billing

    root = tmp_path / "central"
    remote = tmp_path / "remote"
    lane = "a3"
    descriptor = {"root": str(remote)}
    cfg = {
        "base_commit": BASE,
        "code_sha256": SHA,
        "lanes": {
            k: {
                "slots": 1,
                "credit_cap_usd": ops.CAPS[k],
                "hourly_usd": 1.05,
                "provider": "aws" if k.startswith("a") else "modal",
            }
            for k in ops.LANES
        },
        "bindings": {},
    }
    cfg["lanes"][lane] = config(lane, descriptor)
    jobs = ops.graph("late", primary=1, efficiency=1, sorting=0)
    states = {j.id: {"status": "complete", "lane": j.lane, "attempt": 1} for j in jobs if j.lane != lane}
    for j in jobs:
        if j.lane == lane:
            manifest = {
                "task": j.task,
                "arm": j.arm,
                "seed": j.seed,
                "base_commit": BASE,
                "lr": None,
                "inputs": {},
            }
            path = root / (j.id + ".json")
            write_json(path, manifest)
            cfg["bindings"][j.id] = {"path": str(path), "sha256": payload_hash(manifest)}
    selected = {"mode": "late", "at": ops.NOON.isoformat(), "jobs": [asdict(j) for j in jobs]}
    write_json(root / "selected.json", selected)
    write_json(root / "state.json", states)
    store = ctrl.store_for(descriptor)
    reg = ctrl.registration(lane, cfg["lanes"][lane], checked(lane))
    reg["seen_at"] = reg["verified_at"] = ctrl.now_utc().isoformat()
    ctrl.send(store, "control/registration.json", reg)
    # Select the frozen schedule whatever day this offline test is run.
    monkeypatch.setattr(ops, "NOON", ctrl.now_utc() - timedelta(hours=1))
    monkeypatch.setattr(ops, "CUTOFF", ctrl.now_utc() + timedelta(days=2))
    monkeypatch.setattr(ops, "adapter", lambda *args: pytest.fail("hub invoked recipient's worker account"))
    monkeypatch.setattr(lag_ops_billing, "refresh", lambda *args: {"accounts": {}})
    summary = ops.tick(root, cfg, dispatch=True)
    assert not summary["terminal"]
    assert summary["exceptions"] == [
        "a2: missed noon start; no verified slots",
        "a3: missed noon start; capacity was first verified after the deadline",
        "m3: missed noon start; no verified slots",
    ]
    assert set(store.read_json("control/plan.json")["requests"]) == {"cd-101-F32", "cd-101-R2"}
    assert not store.list_keys("control/requests/")


def test_first_registered_lane_receives_protected_work_from_hub_before_freeze(tmp_path, monkeypatch):
    from maxrl import lag_ops_billing

    clock = ctrl.now_utc()
    monkeypatch.setattr(ops, "NOON", clock + timedelta(hours=8))
    monkeypatch.setattr(ops, "CUTOFF", clock + timedelta(days=4))
    monkeypatch.setattr(lag_ops_billing, "refresh", lambda *args: {"accounts": {}})
    root = tmp_path / "hub"
    descriptors = {lane: {"root": str(tmp_path / lane)} for lane in ctrl.LANE_SLOTS}
    lanes = {lane: config(lane, desc) for lane, desc in descriptors.items()}
    for lane in ("m1", "m2", "a1"):
        lanes[lane] = {
            "provider": "modal" if lane != "a1" else "aws",
            "slots": 0,
            "credit_cap_usd": ops.CAPS[lane],
            "hourly_usd": 1,
        }
    job = next(j for j in ops.graph("late", sorting=3) if j.id == "sort-calibrate")
    manifest = {"task": job.task, "arm": job.arm, "seed": job.seed, "base_commit": BASE, "inputs": {}}
    path = root / "manifest.json"
    write_json(path, manifest)
    cfg = {
        "lanes": lanes,
        "base_commit": BASE,
        "code_sha256": SHA,
        "bindings": {job.id: {"path": str(path), "sha256": payload_hash(manifest)}},
    }
    write_json(root / "state.json", {"smoke": {"lane": "m1", "attempt": 1, "status": "complete"}})
    m3 = ctrl.store_for(descriptors["m3"])
    reg = ctrl.registration(
        "m3", lanes["m3"], {**checked("m3"), "slots": 3, "verified_at": clock.isoformat()}
    )
    ctrl.send(m3, "control/registration.json", reg)
    summary = ops.tick(root, cfg, dispatch=True)
    assert summary["mode"] == "preplan" and not (root / "selected.json").exists()
    assert m3.list_keys("control/requests/") == ["control/requests/sort-calibrate.1.json"]
    assert ops.read_json(root / "state.json")[job.id]["status"] == "submitted"
    assert all(not ctrl.store_for(descriptors[k]).list_keys("control/requests/") for k in ("a2", "a3"))
