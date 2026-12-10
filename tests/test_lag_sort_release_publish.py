"""Release both optional m3 blocks on the frozen recipient protocol."""

from datetime import timedelta
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from os import environ
from types import SimpleNamespace

import pytest

from maxrl import lag_ops as ops
from maxrl.lag_ops_worker import payload_hash, write_json
from scripts import lag_portable_control as ctrl


@pytest.fixture
def lane(tmp_path, monkeypatch):
    root = tmp_path / "controller"
    clock = ops.NOON + timedelta(hours=6)
    # The real timer builds the forecast shortly before it publishes.
    forecast_at = clock - timedelta(seconds=1)
    monkeypatch.setattr(ctrl, "now_utc", lambda: clock)
    prefix = [j for j in ops.graph("late", sorting=3) if j.lane == "m3"]
    extra = ops.sorting_extension_jobs()
    selected = {"mode": "late", "at": ops.NOON.isoformat(), "jobs": []}
    write_json(root / "selected.json", selected)
    write_json(root / "capacity-additions/m3.json", {
        "lane": "m3", "selection_sha256": payload_hash(selected), "jobs": [j.record() for j in prefix],
        "verified_at": ops.NOON.isoformat(),
    })
    descriptor = {"root": str(tmp_path / "exchange")}
    store = ctrl.store_for(descriptor)
    cfg = dict(provider="exchange", exchange=descriptor, slots=3, hourly_usd=1.1,
               credit_cap_usd=220., external_commitment_usd=12., code_sha256="a" * 64)
    config = {"bindings": {}, "lanes": {"m3": cfg}, "base_commit": "b" * 40}
    requests = {}
    for j in prefix + extra:
        manifest = dict(task=j.task, arm=j.arm, seed=j.seed, lr=j.lr, inputs={}, base_commit=config["base_commit"])
        path = root / "manifests" / (j.id + ".json")
        write_json(path, manifest)
        config["bindings"][j.id] = {"path": str(path), "sha256": payload_hash(manifest)}
        if j in prefix:
            requests[j.id] = dict(job=j.id, attempt=1, hourly_usd=cfg["hourly_usd"], timeout_seconds=3400,
                                  code_sha256=cfg["code_sha256"], finish_by=ops.CUTOFF.isoformat(), manifest=manifest)
    names = list(requests)
    original = {key: cfg[key] for key in ("slots", "code_sha256", "credit_cap_usd", "external_commitment_usd")}
    original.update(lane="m3", mode="late", frozen_at=ops.NOON.isoformat(), order=names,
                    selection_sha256=payload_hash(selected), requests=requests, finish_by=ops.CUTOFF.isoformat(),
                    scheduled_starts=dict.fromkeys(names, ops.NOON.isoformat()), verified_dependencies=["smoke"])
    ctrl.send(store, "control/plan.json", original)
    reg = ctrl.registration("m3", cfg, dict(status="verified", verified_at=ops.NOON.isoformat(), account="abc"))
    ctrl.send(store, "control/registration.json", {**reg, "seen_at": clock.isoformat()})
    approval = ops.sorting_extension_receipt(root, selected, payload_hash(original))
    write_json(root / "sorting-extension-m3.json", approval)
    jobs = [ops.Job(**row) for row in ops.effective_selection(root, selected)["jobs"]]
    spans = {j.id: (forecast_at, forecast_at) for j in prefix}
    duration = timedelta(seconds=ctrl.SORTING_TIMEOUT)
    spans.update({j.id: (forecast_at + n // 3 * duration, forecast_at + (n // 3 + 1) * duration)
                  for n, j in enumerate(extra)})
    # An unrelated lane can finish later or report an exception without affecting m3.
    schedule = dict(spans=spans, finish=ops.CUTOFF, reserved_usd={"m3": 50},
                    exceptions=["m3: all verified slots committed", "a3: unrelated failure"])
    states = {}

    def publish():
        return ctrl.publish_sorting_extension(root, config, states, jobs, schedule)

    def remote_complete():
        ctrl.send(store, "control/lane-status.json", {"jobs": {
            name: {"state": {"attempt": 1, "status": "complete"}, "request": req}
            for name, req in requests.items()
        }})

    return SimpleNamespace(**locals())


def test_atomic_append_barrier_and_idempotent_release(lane):
    t = lane
    historical = t.original.copy()
    assert ctrl.publish_plans(t.root, t.config, t.states, t.jobs, t.schedule) == []
    held = ctrl.get(t.store, "control/plan.json")
    extra = [j.id for j in t.extra]
    assert len(held["order"]) == 40 and held["order"] == t.names + extra
    assert held["sorting_extension"]["after_complete"] == t.names
    for name in t.names:
        assert held["requests"][name] == historical["requests"][name]
        assert held["scheduled_starts"][name] == historical["scheduled_starts"][name]
    for key in historical.keys() - {"order", "requests", "scheduled_starts"}:
        assert held[key] == historical[key]
    assert ctrl.get(t.store, f"control/plan-history/{payload_hash(historical)}.json") == historical
    assert t.store.list_keys("control/requests/") == []
    stage = ctrl.get(t.store, ctrl.SORTING_STAGE)
    assert held["sorting_extension"]["stage_sha256"] == payload_hash(stage)
    for name in extra:
        req = held["requests"][name]
        assert stage["requests"][name] == req
        assert payload_hash(req["manifest"]) == t.config["bindings"][name]["sha256"]
        assert held["scheduled_starts"][name] == req["finish_by"] == ops.PREFERRED.isoformat()
        assert req["timeout_seconds"] == 9240 and ctrl.safe_request("m3", req).priority == 8
    assert t.publish() == "held"
    t.states.update({name: {"status": "complete", "lane": "m3"} for name in t.names})
    assert t.publish() == "held"  # Local completion alone cannot release training.
    t.remote_complete()
    t.states[t.names[-1]]["status"] = "running"
    assert t.publish() == "held"
    t.states[t.names[-1]]["status"] = "complete"
    assert t.publish() == "released"
    active = ctrl.get(t.store, "control/plan.json")
    assert active == {**held, "scheduled_starts": {**historical["scheduled_starts"],
                                                   **dict.fromkeys(extra, t.clock.isoformat())}}
    assert ctrl.get(t.store, f"control/plan-history/{payload_hash(held)}.json") == held
    assert t.publish() == "active"
    assert ctrl.get(t.store, ctrl.SORTING_STAGE) == stage


@pytest.mark.parametrize("fault", ["stale", "credit", "deadline", "prior", "manifest", "protected_overlap"])
def test_no_partial_release_on_invalid_binding_or_reservation(lane, fault):
    t = lane
    name = t.extra[-1].id
    if fault == "stale":
        reg = ctrl.get(t.store, "control/registration.json")
        ctrl.send(t.store, "control/registration.json", {**reg, "seen_at": ops.NOON.isoformat()})
    elif fault == "credit":
        t.cfg["metered_study_usd"] = 190.
    elif fault == "deadline":
        # The model projections fit; the twelve actual bounded requests cannot.
        late = ops.PREFERRED - timedelta(hours=6)
        t.schedule["spans"].update(dict.fromkeys(t.names, (late, late)))
        t.schedule["spans"].update({j.id: (late, late + timedelta(minutes=1)) for j in t.extra})
    elif fault == "protected_overlap":
        t.schedule["spans"][t.names[-1]] = t.schedule["spans"][name]
    elif fault == "prior":
        ctrl.send(t.store, "control/plan.json", {**t.original, "frozen_at": t.clock.isoformat()})
    else:
        t.config["bindings"][name]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        t.publish()
    assert ctrl.get(t.store, ctrl.SORTING_STAGE) is None
    assert ctrl.get(t.store, "control/plan.json")["order"] == t.names


def test_retry_after_lost_plan_write_and_refuse_conflicting_change(lane, monkeypatch):
    t = lane
    default = type(t.store).replace_json
    monkeypatch.setattr(type(t.store), "replace_json", lambda *a: (_ for _ in ()).throw(FileExistsError("conflict")))
    with pytest.raises(FileExistsError):
        t.publish()
    assert ctrl.get(t.store, ctrl.SORTING_STAGE)
    assert ctrl.get(t.store, "control/plan.json") == t.original
    monkeypatch.setattr(type(t.store), "replace_json", default)
    assert t.publish() == "held"
    held = ctrl.get(t.store, "control/plan.json")
    ctrl.send(t.store, "control/plan.json", {**held, "slots": 2})
    with pytest.raises(ValueError, match="overwrite"):
        t.publish()


@pytest.mark.parametrize("module", ["current", "shipped"])
def test_original_recipient_start_gate(lane, module, monkeypatch):
    recipient = ctrl
    if module == "shipped":
        if "LAG_SORTING_RECIPIENT_CONTROL" not in environ:
            pytest.skip("set LAG_SORTING_RECIPIENT_CONTROL to the shipped recipient module")
        shipped = Path(environ["LAG_SORTING_RECIPIENT_CONTROL"])
        spec = spec_from_file_location("shipped_m3_control", shipped)
        recipient = module_from_spec(spec)
        spec.loader.exec_module(recipient)
    t = lane
    assert t.publish() == "held"
    plan = ctrl.get(t.store, "control/plan.json")
    for j in t.extra:
        req = plan["requests"][j.id]
        assert recipient.safe_request("m3", req).priority == 8
        assert not recipient.optional_fits(plan, plan["requests"], {}, req, "m3", t.cfg, t.clock)
    # Exercise the real recipient selection loop with every protected export
    # complete and idle slots, including its hard finish-by gate at the deadline.
    local = t.root.parent / "recipient"
    cfg = {**t.cfg, "provider": "modal"}
    checked = {"status": "verified", "verified_at": t.clock.isoformat(), "account": "abc"}
    monkeypatch.setattr(recipient, "reconcile_native", lambda *args: None)
    monkeypatch.setattr(recipient, "reserve_local", lambda *args: pytest.fail("held request launched"))
    monkeypatch.setattr(recipient, "trigger_transfer", lambda *args: None)
    for j in t.extra:
        write_json(recipient.install_receipt(local, "m3", j.id), {"phase": "complete"})
    for name in t.names:
        write_json(recipient.export_receipt(local, "m3", name), {"phase": "complete"})
    for clock in (t.clock, ops.PREFERRED):
        states = {name: {"attempt": 1, "status": "complete", "lane": "m3", "attempts": []} for name in t.names}
        assert not recipient.run_lane(local, "m3", cfg, t.store, checked, states, clock)
        assert all(states.get(j.id, {}).get("status") in (None, "blocked") for j in t.extra)
