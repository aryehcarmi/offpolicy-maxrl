"""Exercise the recipient's existing Sorting admission rules on a 28+12 job plan."""

from copy import deepcopy
from datetime import timedelta

from maxrl import lag_ops as ops
from maxrl.lag_ops_worker import write_json
from scripts import lag_portable_control as recipient


def test_twenty_eight_existing_jobs_then_twelve_held_optional_requests(tmp_path, monkeypatch):
    clock = ops.NOON + timedelta(hours=6)
    deadline = ops.PREFERRED.isoformat()
    lane = "m3"
    native = dict(provider="modal", slots=3, hourly_usd=1.2126, credit_cap_usd=100.0,
                  external_commitment_usd=0.0, code_sha256="f" * 64)
    checked = dict(native, lane=lane, status="verified", verified_at=clock.isoformat())
    jobs = [j for j in ops.graph("upgrade") if j.lane == lane and j.task == "sorting"]
    added = [j.id for j in jobs if j.seed in (204, 205)]
    old = [j.id for j in jobs if j.id not in added]
    assert len(old) == 28 and len(added) == 12
    requests = {
        j.id: dict(job=j.id, attempt=1, code_sha256=native["code_sha256"], hourly_usd=native["hourly_usd"],
                   timeout_seconds=3600, finish_by=deadline if j.id in added else ops.CUTOFF.isoformat(),
                   manifest=dict(task=j.task, seed=j.seed, arm=j.arm, lr=j.lr))
        for j in jobs
    }
    plan = dict(lane=lane, mode="late", code_sha256=native["code_sha256"], slots=3, credit_cap_usd=100.0,
                external_commitment_usd=0.0, order=old+added, requests=requests, verified_dependencies=["smoke"],
                scheduled_starts={job: deadline for job in added})
    store = recipient.store_for({"root": str(tmp_path / "exchange")})
    root = tmp_path / "recipient"
    for job in requests:
        write_json(recipient.install_receipt(root, lane, job), {"job": job})
    for job in old:
        write_json(recipient.export_receipt(root, lane, job), {"phase": "complete"})
    launched = []

    def submit(action, config, request_path):
        assert action == "submit" and config is native
        job = ops.read_json(request_path)["job"]
        launched.append(job)
        return {"handle": job}

    monkeypatch.setattr(ops, "adapter", submit)
    monkeypatch.setattr(recipient, "reconcile_native", lambda *args: None)
    monkeypatch.setattr(recipient, "trigger_transfer", lambda *args: None)
    states = {job: dict(status="complete", attempt=1, lane=lane) for job in old}
    prior_job = "sort-203-Oracle-shuffle"
    states[prior_job].update(status="running", started_at=clock.isoformat(), reserved_until=(clock + timedelta(hours=1)).isoformat())
    store.write_json("control/plan.json", plan)
    assert all(not recipient.optional_fits(plan, requests, states, requests[j], lane, native, clock) for j in added)
    recipient.run_lane(root, lane, native, store, checked, states, clock)
    assert not launched  # Two free slots, every install receipt already present.
    states[prior_job]["status"] = "complete"
    recipient.run_lane(root, lane, native, store, checked, states, clock)
    assert not launched  # All three slots free. Only the hub can open the gate.
    expired = deepcopy(states)
    recipient.run_lane(root, lane, native, store, checked, expired, ops.PREFERRED)
    assert not launched  # Once the held start arrives there is no time left to run.

    plan["scheduled_starts"].update({job: clock.isoformat() for job in added})
    store.write_json("control/plan.json", plan, immutable=False)
    recipient.run_lane(root, lane, native, store, checked, states, clock)
    assert launched == ["sort-204-C", "sort-204-Fresh", "sort-204-SNIS"]
    recipient.run_lane(root, lane, native, store, checked, states, clock)
    assert len(launched) == 3
    states["sort-204-Fresh"]["status"] = "complete"
    recipient.run_lane(root, lane, native, store, checked, states, clock)
    assert launched[3:] == ["sort-205-C"]  # Seed 204's matched arms still await its Count schedule.
    states["sort-204-C"]["status"] = "complete"
    recipient.run_lane(root, lane, native, store, checked, states, clock)
    assert launched[4:] == ["sort-204-M-match"]
