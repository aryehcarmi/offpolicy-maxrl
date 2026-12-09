"""Coordinate a lane across independently authenticated hosts using a private exchange."""

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import math
from dataclasses import replace
from pathlib import Path
import re
import subprocess
import sys
import time

from maxrl import lag_ops as ops
from maxrl.lag_ops_worker import payload_hash, validate_request, write_json


LANE_SLOTS = {"m3": 3, "a2": 1, "a3": 2}
PREPLAN_JOBS = frozenset(j.id for j in ops.graph("late", sorting=3))
LIVE = {"submitting", "submitted", "running"}
PROGRESS = {
    "stage",
    "step",
    "next_step",
    "global_step",
    "timestamp",
    "progress_at",
    "at",
    "started_at",
    "attempt",
    "elapsed_seconds",
    "generated_responses",
    "generated_tokens",
    "responses",
    "tokens",
    "estimated_usd",
    "estimated_spend",
    "stage_timings",
    "recent_steps",
    "stage_seconds",
    "gradient_norm",
    "loss",
    "peak_gpu_memory",
    "schedule_ready",
    "continuation_ready",
    "validation_artifacts",
    "hourly_usd",
    "hardware",
    "transfer_seconds",
    "setup_seconds",
    "failure_type",
}


def store_for(cfg):
    from scripts.lag_portable_store import Store

    return Store(cfg)


def get(store, key):
    try:
        return store.read_json(key)
    except FileNotFoundError:
        return None


def send(store, key, value, *, immutable=False):
    store.write_json(key, value, immutable=immutable)


def now_utc():
    return datetime.now(timezone.utc)


def registration(lane, native, checked):
    if not checked or checked.get("status") not in ("verified", "unavailable"):
        return None
    status = checked["status"]
    row = {
        k: checked.get(k, native.get(k))
        for k in ("slots", "hourly_usd", "credit_cap_usd", "external_commitment_usd", "code_sha256")
    }
    row.update(lane=lane, status=status, verified_at=checked.get("verified_at") or checked.get("started_at"))
    if checked.get("account"):
        row["account_fingerprint"] = payload_hash(
            ["lag-window-v1", "aws" if lane.startswith("a") else "modal", checked["account"]]
        )
    if status == "unavailable":
        row["slots"] = 0
    return row


def validate_registration(lane, native, row):
    if row["lane"] != lane or row["status"] not in ("verified", "unavailable"):
        raise ValueError("Invalid capacity registration")
    if row["code_sha256"] != native["code_sha256"]:
        raise ValueError(f"{lane} registered a different integration release")
    slots = row["slots"]
    if (
        type(slots) is not int
        or not 0 <= slots <= LANE_SLOTS[lane]
        or (slots > 0) != (row["status"] == "verified")
    ):
        raise ValueError(f"Unexpected verified capacity for {lane}")
    cap = ops.bounded_number(row["credit_cap_usd"])
    if cap > ops.CAPS[lane] or ops.bounded_number(row["external_commitment_usd"]) > cap:
        raise ValueError(f"Invalid verified credit limit on {lane}")
    if slots:
        ops.bounded_number(row["hourly_usd"], 0.00001)


def safe_request(lane, req):
    validate_request(req)
    j = next((j for j in ops.graph("upgrade") if j.id == req["job"] and j.lane == lane), None)
    if (
        j is None
        or not req.get("manifest")
        or (req["manifest"]["task"], req["manifest"]["arm"], req["manifest"]["seed"])
        != (j.task, j.arm, j.seed)
    ):
        raise ValueError(f"Request identity conflicts with prespecified {lane} job")
    if datetime.fromisoformat(req["finish_by"]) > ops.CUTOFF:
        raise ValueError("Request exceeds the training cutoff")
    if req.get("manifest", {}).get("lr") != j.lr and j.task == "sorting":
        raise ValueError("Request conflicts with frozen tuning grid")
    return j


def request_key(req):
    return f"control/requests/{req['job']}.{req['attempt']}.json"


def status_key(req):
    return f"control/status/{req['job']}.{req['attempt']}.json"


def remote_adapter(action, lane, path):
    """Early released commands use immutable request IDs until the full lane plan is frozen."""
    req = ops.read_json(path)
    safe_request(lane["lane"], req)
    s = store_for(lane["exchange"])
    if action == "submit":
        if req["job"] not in PREPLAN_JOBS:
            raise ValueError("Explicit preplan releases are restricted to protected jobs")
        if (
            not lane.get("slots")
            or req["code_sha256"] != lane["code_sha256"]
            or req["hourly_usd"] != lane["hourly_usd"]
        ):
            raise ValueError("Preplan release differs from the verified lane capacity, source or price")
        send(s, request_key(req), req, immutable=True)
        return {"handle": f"exchange/{req['job']}/{req['attempt']}"}
    row = get(s, status_key(req))
    if not row:
        return {}
    if row["request_sha256"] != payload_hash(req):
        raise ValueError("Remote provider status belongs to a different request")
    return row["provider"]


def remote_lanes(config):
    return {k: v for k, v in config["lanes"].items() if v.get("provider") == "exchange"}


def sync_hub(root, config, states):
    problems = []
    fingerprints = set()
    for details in config["lanes"].values():
        if details.get("provider") == "aws" and details.get("aws_config"):
            cfg = ops.read_json(details["aws_config"], {})
            bucket = cfg.get("s3_workspace", "").removeprefix("s3://").split("/")[0]
            account = bucket.rsplit("-", 1)[-1]
            if account.isdigit() and len(account) == 12:
                fingerprints.add(payload_hash(["lag-window-v1", "aws", account]))
    for lane, cfg in remote_lanes(config).items():
        try:
            store = store_for(cfg["exchange"])
            verified = get(store, "control/registration.json")
            if verified is not None:
                validate_registration(lane, cfg, verified)
                fp = verified.get("account_fingerprint")
                if fp is not None and fp in fingerprints:
                    raise ValueError("Provider account is already supplying another lane")
                if fp:
                    fingerprints.add(fp)
                cfg.update(
                    {
                        k: verified[k]
                        for k in ("slots", "hourly_usd", "credit_cap_usd", "external_commitment_usd")
                        if verified[k] is not None
                    }
                )
                write_json(root / "noon" / (lane + ".json"), verified)
                seen = verified.get("seen_at") or verified["verified_at"]
                if seen and now_utc() - datetime.fromisoformat(seen) > timedelta(minutes=30):
                    cfg["slots"] = 0
                    problems.append(f"{lane}: recipient supervisor has not registered for 30 minutes")
            else:
                cfg["slots"] = 0
            progress = get(store, "control/lane-status.json") or {}
            if progress.get("exceptions"):
                problems.extend(f"{lane}: {str(msg)[:240]}" for msg in progress["exceptions"])
            frozen = get(store, "control/plan.json")

            if progress.get("billing") is not None:
                cfg["portable_billing"] = progress["billing"]
                cfg["metered_study_usd"] = progress["billing"].get("metered_usd") or 0.0
            for name, row in progress.get("jobs", {}).items():
                req = row["request"]
                safe_request(lane, req)
                if name != req["job"] or req["code_sha256"] != cfg["code_sha256"]:
                    raise ValueError("Invalid remote job binding")
                binding = ops.lookup_manifest(
                    config, next(j for j in ops.graph("upgrade") if j.id == name), check_transfer=False
                )
                if binding is None or req["manifest"] != binding["manifest"]:
                    raise ValueError("Recipient result differs from the fixed manifest")
                attr = row["state"]
                if attr["attempt"] != req["attempt"] or attr["status"] not in LIVE | ops.TERMINAL | {
                    "pending"
                }:
                    raise ValueError("Invalid remote progress state")
                state = {
                    k: attr[k]
                    for k in (
                        "attempt",
                        "status",
                        "handle",
                        "accounted_usd",
                        "started_at",
                        "reserved_until",
                        "attempts",
                        "heartbeat",
                        "control_error",
                    )
                    if k in attr
                }
                state["lane"] = lane
                prior = states.get(name, {})
                if prior.get("attempt", 0) > req["attempt"]:
                    continue
                if prior.get("status") == "complete" and state["status"] != "complete":
                    continue
                path = root / "requests" / f"{name}.{req['attempt']}.json"
                saved = ops.read_json(path)
                if saved is not None and saved != req:
                    raise ValueError(f"Conflicting remote request for {name}")
                if saved is None:
                    approved = frozen.get("requests", {}).get(name) if frozen else None
                    if approved is None:
                        approved = get(store, request_key({**req, "attempt": 1}))
                    if approved is None or {**approved, "attempt": req["attempt"]} != req:
                        raise ValueError(f"No matching hub authorization for remote job {name}")
                    write_json(path, req)
                # The original release remains in this recipient's queue even
                # if its provider has temporarily refused a native launch.
                state["remote_authorized"] = True
                if attr.get("deferral_reason") and state["status"] == "pending":
                    state["deferral_reason"] = attr["deferral_reason"]
                    state["deferred_timeout_seconds"] = req["timeout_seconds"]
                    state["quota_retry_at"] = datetime.fromisoformat(attr["quota_retry_at"]).isoformat()
                states[name] = state
        except Exception as exc:
            cfg["slots"] = 0
            problems.append(f"{lane}: exchange sync failed ({exc})")
    return problems


SORTING_STAGE = "control/sorting-extension-m3.json"
SORTING_UNLOCK = "control/sorting-extension-m3-unlock.json"
SORTING_TIMEOUT = 9240


def _replace_sorting_plan(store, previous, updated):
    send(store, f"control/plan-history/{payload_hash(previous)}.json", previous, immutable=True)
    try:
        store.replace_json("control/plan.json", previous, updated)
    except FileExistsError:
        if get(store, "control/plan.json") != updated:
            raise


def _check_sorting_capacity(registered, cfg, previous, schedule, now, deadline, optional, states):
    validate_registration("m3", cfg, registered)
    seen = datetime.fromisoformat(registered["seen_at"])
    if (registered["status"] != "verified" or not registered.get("account_fingerprint")
            or not now - timedelta(minutes=30) <= seen <= now or now >= deadline
            or any(registered[k] != cfg[k] for k in
                   ("slots", "credit_cap_usd", "external_commitment_usd", "hourly_usd"))
            or any(registered[k] != previous[k] for k in
                   ("slots", "credit_cap_usd", "external_commitment_usd"))
            or any(req["hourly_usd"] != registered["hourly_usd"] for req in previous["requests"].values())):
        raise ValueError("Sorting extension requires current verified m3 capacity, price and credit")
    # The other lanes and already occupied m3 slots do not constrain a queued
    # release. Start a separate exact-duration suffix forecast at the last
    # protected finish, carrying forward its remaining cost reservation.
    spans = schedule["spans"]
    ends = [spans.get(name, (None, None))[1] for name in previous["order"]]
    if any(end is None for end in ends):
        raise ValueError("Missing protected m3 finish in sorting forecast")
    protected_finish = max(ends)
    barrier = max(now, protected_finish)
    forecast_extra = 0.
    for j in optional:
        start, end = spans.get(j.id, (None, None))
        if start is None or end is None or start < protected_finish or end > deadline or end <= start:
            raise ValueError(f"Missing, overlapping or late sorting forecast for {j.id}")
        forecast_extra += (end - start).total_seconds() / 3600 * cfg["hourly_usd"]
    prior_reservation = max(0., schedule["reserved_usd"]["m3"] - forecast_extra)
    accrued = max(cfg.get("metered_study_usd") or 0., sum(
        s.get("accounted_usd", 0.) for s in states.values() if s.get("lane") == "m3"))
    extra_ids = {j.id for j in optional}
    scoped = [replace(j, hours=SORTING_TIMEOUT / 4320, deps=tuple(d for d in j.deps if d in extra_ids))
              for j in optional]
    lane = {**cfg, "profiles": {}, "available_at": barrier.isoformat(), "metered_study_usd": accrued,
            "external_commitment_usd": cfg["external_commitment_usd"] + prior_reservation}
    bounds = ops.forecast(scoped, {"m3": lane}, {}, barrier)
    if bounds["exceptions"] or bounds["finish"] > deadline:
        raise ValueError("Sorting reservations exceed verified m3 credit or the approved deadline")


def publish_sorting_extension(root, config, states, jobs, schedule):
    """Append the twelve held m3 requests together, then unlock their starts after protected completion."""
    selected = ops.read_json(root / "selected.json")
    approval = ops.read_json(root / "sorting-extension-m3.json")
    if not approval or approval != ops.sorting_extension_receipt(root, selected, approval["prior_plan_sha256"]):
        raise ValueError("Missing or invalid local two-block sorting release")
    prefix, extra = approval["prior_order"], approval["jobs"]
    if [j.id for j in jobs if j.lane == "m3"] != prefix + extra:
        raise ValueError("Effective sorting allocation differs from the approved prefix and two blocks")
    cfg = config["lanes"]["m3"]
    if cfg["provider"] != "exchange":
        raise ValueError("Sorting extension requires the original recipient exchange")
    store = store_for(cfg["exchange"])
    current = get(store, "control/plan.json")
    prior_sha = approval["prior_plan_sha256"]
    original = current if payload_hash(current) == prior_sha else get(store, f"control/plan-history/{prior_sha}.json")
    if (not original or payload_hash(original) != prior_sha or original["order"] != prefix
            or set(original["requests"]) != set(prefix) or original["lane"] != "m3"
            or original["selection_sha256"] != payload_hash(selected) or original["code_sha256"] != cfg["code_sha256"]):
        raise ValueError("Private plan differs from the approved protected m3 plan")
    optional = ops.sorting_extension_jobs()
    deadline = datetime.fromisoformat(approval["finish_by"])
    requests = {}
    for j in optional:
        binding = ops.lookup_manifest(config, j, check_transfer=False)
        if not binding:
            raise ValueError(f"Missing original sorting manifest for {j.id}")
        req = dict(job=j.id, attempt=1, code_sha256=original["code_sha256"],
                   hourly_usd=original["requests"][prefix[0]]["hourly_usd"], timeout_seconds=SORTING_TIMEOUT,
                   finish_by=approval["finish_by"], **binding)
        safe_request("m3", req)
        requests[j.id] = req
    stage = get(store, SORTING_STAGE)
    # Bind to the recipient registration even if its account later changes.
    current_is_original = current == original
    reg = None
    if current_is_original or stage is None:
        reg = get(store, "control/registration.json") or {}
        fingerprint = reg.get("account_fingerprint")
    else:
        fingerprint = stage["account_fingerprint"]
    expected = dict(approval=approval, requests=requests, account_fingerprint=fingerprint,
                    slots=original["slots"], credit_cap_usd=original["credit_cap_usd"],
                    external_commitment_usd=original["external_commitment_usd"],
                    code_sha256=original["code_sha256"])
    if stage is not None and expected != stage:
        raise ValueError("Existing staged sorting requests conflict with the approved release")
    hold_starts = {**original["scheduled_starts"], **dict.fromkeys(extra, approval["finish_by"])}
    held = {**original, "order":prefix + extra, "requests":{**original["requests"], **requests},
            "scheduled_starts":hold_starts, "sorting_extension":{"stage_sha256":payload_hash(expected),
            "after_complete":prefix, "finish_by":approval["finish_by"]}}
    unlock = get(store, SORTING_UNLOCK)
    released = None
    if unlock is not None:
        if (current_is_original or unlock.get("held_plan_sha256") != payload_hash(held)
                or datetime.fromisoformat(unlock["released_at"]) >= deadline):
            raise ValueError("Existing optional sorting unlock belongs to a different plan")
        released = {**held, "scheduled_starts":{**original["scheduled_starts"], **dict.fromkeys(extra, unlock["released_at"])}}
        if current == released:
            return "active"
    if not current_is_original and (stage is None or current != held):
        raise ValueError("Cannot overwrite changed m3 plan")
    if current_is_original:
        now = now_utc()
        _check_sorting_capacity(reg, cfg, original, schedule, now, deadline, optional, states)
        if (get(store, "control/terminal.json") is not None
                or any(k.split("/")[-1].split(".")[0] in extra for k in store.list_keys("control/requests/"))):
            raise ValueError("Cannot append sorting blocks after terminal release or explicit optional dispatch")
        send(store, SORTING_STAGE, expected, immutable=True)
        _replace_sorting_plan(store, original, held)
    if not all(states.get(k, {}).get("status") == "complete" and states[k].get("lane") == "m3" for k in prefix):
        return "held"
    # The shipped recipient publishes "complete" only once its ordinary artifacts
    # are exported. Recheck all protected results directly before releasing either block.
    progress = get(store, "control/lane-status.json") or {}
    for name in prefix:
        public = progress.get("jobs", {}).get(name, {})
        if public.get("state", {}).get("status") != "complete":
            return "held"
        req = public["request"]
        if (req != {**original["requests"][name], "attempt":req["attempt"]} or req["attempt"] not in (1, 2)
                or public["state"].get("attempt") != req["attempt"]):
            raise ValueError(f"Protected completion for {name} differs from its original request")
    now = now_utc()
    reg = get(store, "control/registration.json") or {}
    _check_sorting_capacity(reg, cfg, original, schedule, now, deadline, optional, states)
    if reg["account_fingerprint"] != fingerprint or get(store, "control/terminal.json") is not None:
        raise ValueError("Cannot unlock sorting for a changed or terminal recipient")
    if unlock is None:
        unlock = {"held_plan_sha256":payload_hash(held), "released_at":now.isoformat()}
        send(store, SORTING_UNLOCK, unlock, immutable=True)
        released = {**held, "scheduled_starts":{**original["scheduled_starts"], **dict.fromkeys(extra, unlock["released_at"])}}
    _replace_sorting_plan(store, held, released)
    return "released"


def publish_plans(root, config, states, jobs, schedule):
    """Publish each lane's authorized jobs, preserving every nonempty allocation."""
    issues = []
    selected = ops.read_json(root / "selected.json")
    if not selected:
        return issues
    selection_sha = payload_hash(selected)
    for lane, cfg in remote_lanes(config).items():
        assigned = [j for j in jobs if j.lane == lane]
        if assigned and not cfg.get("slots"):
            continue
        try:
            if lane == "m3" and (root / "sorting-extension-m3.json").is_file():
                publish_sorting_extension(root, config, states, jobs, schedule)
                continue
            store = store_for(cfg["exchange"])
            existing = get(store, "control/plan.json")
            ids = [j.id for j in assigned]
            original_ids = [row["id"] for row in selected["jobs"] if row["lane"] == lane]
            addition = None
            late = False
            if original_ids != ids:
                addition = ops.read_json(root / "capacity-additions" / (lane + ".json"), {})
                if (
                    original_ids or not ids or addition.get("lane") != lane
                    or addition.get("selection_sha256") != selection_sha
                    or [r["id"] for r in addition.get("jobs", [])] != ids
                    or not set(ids).issubset(PREPLAN_JOBS)
                ):
                    raise ValueError("Jobs differ from the frozen selection and verified capacity addition")
                late = datetime.fromisoformat(addition["verified_at"]) > ops.NOON
                if late and not (
                    ops.complete_late_a3_pairs(ids)
                    and ops.late_admission_approved(root, selection_sha, lane, addition.get("account_fingerprint"))
                ):
                    raise ValueError("Late AWS assignment lacks approval for these paired jobs")
            if existing:
                if existing["selection_sha256"] != selection_sha or existing["lane"] != lane:
                    raise ValueError("Different global selection already frozen")
                if existing["order"] == ids:
                    continue
                if not addition or existing["order"] != [] or existing["requests"] != {}:
                    raise ValueError("Cannot replace a previous job allocation")
            if late:
                registered = get(store, "control/registration.json") or {}
                validate_registration(lane, cfg, registered)
                now = now_utc()
                verified_at = datetime.fromisoformat(registered["verified_at"])
                terms = ("slots", "hourly_usd", "credit_cap_usd", "external_commitment_usd")
                if (
                    registered["status"] != "verified"
                    or registered.get("account_fingerprint") != addition["account_fingerprint"]
                    or not datetime.fromisoformat(addition["verified_at"]) <= verified_at <= now
                    or now - verified_at > timedelta(minutes=30)
                    or not now - timedelta(minutes=30) <= datetime.fromisoformat(registered["seen_at"]) <= now
                    or any(registered[k] != cfg[k] for k in terms)
                    or any(m.startswith(lane + ": insufficient") for m in schedule["exceptions"])
                    or any(end is None or end > ops.CUTOFF for _, end in (schedule["spans"][k] for k in ids))
                    or now >= ops.CUTOFF
                ):
                    raise ValueError("Late AWS assignment requires verified capacity, budget and time for each pair")
            released = {}
            for path in store.list_keys("control/requests/"):
                if path.endswith(".1.json"):
                    req = store.read_json(path)
                    safe_request(lane, req)
                    if req["job"] not in ids or request_key(req) != path:
                        raise ValueError("Frozen selection omitted or renamed a previously released job")
                    released[req["job"]] = req
            requests = {}
            for j in assigned:
                binding = ops.lookup_manifest(config, j, check_transfer=False)
                if not binding:
                    raise ValueError(f"Missing prespecified manifest for {j.id}")
                req = ops.read_json(root / "requests" / f"{j.id}.1.json")
                if j.id in released:
                    if req is not None and req != released[j.id]:
                        raise ValueError(f"Prior release differs from the hub request for {j.id}")
                    req = released[j.id]
                if req is None:
                    start, end = schedule["spans"][j.id]
                    projected = (
                        (end - start).total_seconds()
                        if start and end and end > start
                        else j.hours * 1.2 * 3600
                    )
                    req = dict(
                        job=j.id,
                        attempt=1,
                        code_sha256=cfg["code_sha256"],
                        hourly_usd=cfg["hourly_usd"],
                        timeout_seconds=min(86280, math.ceil(projected)),
                        finish_by=ops.CUTOFF.isoformat(),
                        **binding,
                    )
                safe_request(lane, req)
                requests[j.id] = req
            plan = dict(
                lane=lane,
                mode=selected["mode"],
                selection_sha256=selection_sha,
                credit_cap_usd=cfg["credit_cap_usd"],
                external_commitment_usd=cfg["external_commitment_usd"],
                code_sha256=cfg["code_sha256"],
                slots=cfg["slots"],
                frozen_at=addition.get("at", addition["verified_at"]) if addition else selected["at"],
                finish_by=ops.CUTOFF.isoformat(),
                order=ids,
                requests=requests,
                scheduled_starts={
                    j.id: schedule["spans"][j.id][0].isoformat()
                    for j in assigned
                    if schedule["spans"][j.id][0] is not None
                },
                verified_dependencies=sorted(
                    {d for j in assigned for d in j.deps if ops.dependency_ready(d, states)}
                ),
            )
            if existing:
                # Shipped supervisors read the original key. Keep its prior
                # contents and condition the replacement on that same version.
                send(store, f"control/plan-history/{payload_hash(existing)}.json", existing, immutable=True)
                store.replace_json("control/plan.json", existing, plan)
            else:
                send(store, "control/plan.json", plan, immutable=True)
        except Exception as exc:
            issues.append(f"{lane}: unable to publish frozen queue ({exc})")
    return issues


def final_releases(config, jobs):
    waiting = []
    for lane, cfg in remote_lanes(config).items():
        if not any(j.lane == lane for j in jobs):
            continue
        store = store_for(cfg["exchange"])
        plan = get(store, "control/plan.json")
        if not plan:
            waiting.append(lane)
            continue
        release = {"lane": lane, "terminal": True, "plan_sha256": payload_hash(plan)}
        send(store, "control/terminal.json", release, immutable=True)
        ack = get(store, "control/final-export.json")
        if ack != release:
            waiting.append(lane)
    return waiting


def install_receipt(root, lane, key):
    return root / "portable-state" / lane / "installed" / (key + ".json")


def export_receipt(root, lane, key, final=False):
    return root / "portable-state" / lane / ("sealed-exported" if final else "exported") / (key + ".json")


def transfer_pass(root, lane):
    """Serialize large transfers per lane; progress polling runs in a separate process."""
    cfg = root / "portable.json"
    area = root / "portable-state" / lane
    area.mkdir(parents=True, exist_ok=True)
    with (area / "transfer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        todo = ops.read_json(area / "transfers.json", {})
        errors = []
        for key, action, final in todo.get("work", []):
            marker = (
                install_receipt(root, lane, key)
                if action == "install"
                else export_receipt(root, lane, key, final)
            )
            if marker.exists() and (action == "install" or final):
                continue
            cmd = [
                sys.executable,
                "-m",
                "scripts.lag_portable_artifacts",
                "recipient",
                "--config",
                str(cfg),
                "--lane",
                lane,
                "--job",
                key,
                "--direction",
                action,
            ]
            if final:
                cmd.append("--final")
            result = subprocess.run(cmd, cwd=ops.REPO, check=False)
            if result.returncode == 0:
                write_json(
                    marker,
                    {"job": key, "at": now_utc().isoformat(), "phase": todo.get("states", {}).get(key)},
                )
            elif result.returncode != 75:
                errors.append(f"{key}: {action} exited {result.returncode}")
        write_json(area / "transfer-status.json", {"at": now_utc().isoformat(), "exceptions": errors})


def trigger_transfer(root, lane, work, states):
    area = root / "portable-state" / lane
    write_json(
        area / "transfers.json", {"work": work, "states": {k: x.get("status") for k, x in states.items()}}
    )
    with (area / "transfer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
    if work:
        with (area / "transfer.log").open("a") as log:
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "scripts.lag_portable_control",
                    "transfer",
                    "--root",
                    str(root),
                    "--lane",
                    lane,
                ],
                cwd=ops.REPO,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )


def provider_view(state):
    view = {}
    if state.get("handle") and state["status"] not in {"pending"}:
        view["handle"] = state["handle"]
    if state.get("heartbeat"):
        view["status"] = {k: v for k, v in state["heartbeat"].items() if k in PROGRESS}
    if state.get("attempts") and state["attempts"][-1]["attempt"] == state["attempt"]:
        view["receipt"] = state["attempts"][-1]
    return view


def public_state(state):
    row = {
        k: v
        for k, v in state.items()
        if k
        in (
            "attempt",
            "status",
            "handle",
            "accounted_usd",
            "started_at",
            "reserved_until",
            "attempts",
            "control_error",
            "deferral_reason",
            "quota_retry_at",
        )
    }
    row["heartbeat"] = provider_view(state).get("status", {})
    return row


def reserve_local(root, lane, native, req, states, clock):
    key = req["job"]
    path = root / "requests" / f"{key}.{req['attempt']}.json"
    if path.exists() and ops.read_json(path) != req:
        raise ValueError("Frozen local request changed")
    write_json(path, req)
    s = states.setdefault(key, {})
    s.update(
        status="submitting",
        attempt=req["attempt"],
        lane=lane,
        started_at=clock.isoformat(),
        reserved_until=(clock + timedelta(seconds=req["timeout_seconds"])).isoformat(),
    )
    s.pop("heartbeat", None)
    s.pop("control_error", None)
    s.pop("handle", None)
    for field in ("deferral_reason", "deferred_timeout_seconds", "quota_retry_at"):
        s.pop(field, None)
    write_json(root / "state.json", states)
    result = ops.adapter("submit", native, path)
    if result.get("deferred"):
        ops.defer_submission(s, req, result["deferred"], clock)
        write_json(root / "state.json", states)
        return False
    s.update(status="submitted", handle=result["handle"])
    write_json(root / "state.json", states)
    return True


def reconcile_native(root, live, states, native, lane):
    # Reuse the same provider reconciliation and verified single-retry policy as the hub.
    local = {k: v for k, v in states.items() if v.get("lane") == lane}
    if local:
        for k, s in local.items():
            if s["status"] == "submitting" and not s.get("handle"):
                path = root / "requests" / f"{k}.{s['attempt']}.json"
                response = ops.adapter("status", native, path)
                if not response.get("handle") and datetime.fromisoformat(s["reserved_until"]) > live:
                    # Same request, same EC2 client token / Modal atomic claim after a lost reply.
                    result = ops.adapter("submit", native, path)
                    # A refusal of this replay cannot settle the earlier
                    # ambiguous launch. Leave its reservation in force.
                    if not result.get("deferred"):
                        s.update(status="submitted", handle=result["handle"])
        ops.reconcile(root, states, {"lanes": {lane: native}}, only_lane=lane)


def optional_fits(plan, commands, states, req, lane, cfg, clock):
    """Reserve the remaining protected work before using a slot for an optional branch."""
    if not plan:
        return False
    earliest = plan.get("scheduled_starts", {}).get(req["job"])
    if earliest and clock < datetime.fromisoformat(earliest):
        return False
    scoped = []
    for job in ops.graph("upgrade"):
        if job.id not in commands or job.lane != lane:
            continue
        # The frozen request already includes the 20% timing margin.
        scoped.append(
            replace(
                job,
                deps=tuple(d for d in job.deps if d in commands),
                hours=commands[job.id]["timeout_seconds"] / 4320,
            )
        )
    reserved = {
        **states,
        req["job"]: {
            "status": "running",
            "lane": lane,
            "reserved_until": (clock + timedelta(seconds=req["timeout_seconds"])).isoformat(),
        },
    }
    f = ops.forecast(scoped, {lane: cfg}, reserved, clock)
    return f["finish"] <= ops.CUTOFF and not f["exceptions"]


def run_lane(root, lane, native, store, checked, states, clock):
    reg = registration(lane, native, checked)
    if reg:
        # Failed preflight may precede the native provider configuration. The
        # hub independently checks the release digest of every registration.
        if reg["status"] == "verified" or native.get("code_sha256"):
            validate_registration(lane, native, reg)
        send(store, "control/registration.json", {**reg, "seen_at": clock.isoformat()})
    plan = get(store, "control/plan.json")
    if (
        plan is not None
        and plan.get("lane") == lane
        and plan.get("order") == []
        and not store.list_keys("control/requests/")
    ):
        # Global arbitration assigned no work to this lane. Late arrivals exit without provisioning a worker.
        return True
    if reg is None or reg["status"] != "verified":
        return False
    reconcile_native(root, clock, states, native, lane)
    commands = {}
    explicit = set()
    for key in store.list_keys("control/requests/"):
        if not re.fullmatch(r"control/requests/[A-Za-z0-9._-]+\.[12]\.json", key):
            continue
        request = store.read_json(key)
        safe_request(lane, request)
        if request_key(request) != key:
            raise ValueError("Request object name conflicts with its payload")
        if not plan and request["job"] not in PREPLAN_JOBS:
            raise ValueError("Only protected jobs can run before the global plan is frozen")
        explicit.add(request["job"])
        if request["job"] not in commands or commands[request["job"]]["attempt"] < request["attempt"]:
            commands[request["job"]] = request
    if plan:
        if plan["lane"] != lane or plan["code_sha256"] != reg["code_sha256"]:
            raise ValueError("Global plan does not match verified local release")
        if explicit.difference(plan["order"]):
            raise ValueError("Frozen selection omitted a previously released job")
        for key in plan["order"]:
            req = plan["requests"][key]
            safe_request(lane, req)
            if req["job"] != key:
                raise ValueError("Invalid global job identity")
            if key in commands and commands[key]["attempt"] == 1 and req != commands[key]:
                raise ValueError("Published plan disagrees with prior released request")
            commands.setdefault(key, req)
    limits = min(reg["slots"], plan["slots"]) if plan else reg["slots"]
    cap = min(reg["credit_cap_usd"], plan["credit_cap_usd"]) if plan else reg["credit_cap_usd"]
    external = (
        max(reg["external_commitment_usd"], plan["external_commitment_usd"])
        if plan
        else reg["external_commitment_usd"]
    )
    my = {k: s for k, s in states.items() if s.get("lane") == lane}
    rawbilling = ops.read_json(root / "billing.json", {}).get("accounts", {}).get(lane, {})
    ledger = 0.0
    remaining = 0.0
    busy = 0
    for s in my.values():
        charged = s.get("accounted_usd", 0)
        if s["status"] in LIVE:
            busy += 1
            start, end = (datetime.fromisoformat(s[k]) for k in ("started_at", "reserved_until"))
            previous = sum(a["estimated_usd"] for a in s.get("attempts", []))
            elapsed = max(0, (min(clock, end) - start).total_seconds())
            # Keep the full reservation covered between launch and the first billing or GPU heartbeat.
            charged = max(charged, previous + elapsed / 3600 * reg["hourly_usd"])
            remaining += max(0, (end - clock).total_seconds()) / 3600 * reg["hourly_usd"]
        ledger += charged
    spent = max(ledger, rawbilling.get("metered_usd") or 0.0) + remaining
    work = []
    order = sorted(
        commands,
        key=lambda k: (safe_request(lane, commands[k]).priority, safe_request(lane, commands[k]).seed, k),
    )
    for key in order:
        req = commands[key]
        j = safe_request(lane, req)
        s = states.get(key, {})
        if req["code_sha256"] != reg["code_sha256"] or req["hourly_usd"] != reg["hourly_usd"]:
            raise ValueError("Request conflicts with verified worker release or price")
        if s.get("status") in LIVE | ops.TERMINAL:
            continue
        if req["attempt"] == 2 and s.get("attempt") != 2:
            raise ValueError("Retry lacks verified infrastructure failure")
        if s.get("status") == "pending" and s.get("attempt") == 2:
            req = {**req, "attempt": 2}
        if key not in explicit:
            local_deps = [d for d in j.deps if d in commands]
            if any(
                states.get(d, {}).get("status") in ops.FAILURES and not ops.dependency_ready(d, states)
                for d in local_deps
            ):
                states[key] = {**s, "lane": lane, "attempt": req["attempt"], "status": "blocked",
                               "attempts": s.get("attempts", [])}
                continue
            if not all(ops.dependency_ready(d, states) for d in local_deps):
                continue
            if "smoke" in j.deps and "smoke" not in plan["verified_dependencies"]:
                continue
            # Cross-lane training prerequisites are attested by verified artifact installation.
        if clock + timedelta(seconds=req["timeout_seconds"]) > datetime.fromisoformat(req["finish_by"]):
            states[key] = {**s, "lane": lane, "attempt": req["attempt"], "status": "blocked",
                           "attempts": s.get("attempts", [])}
            continue
        if not install_receipt(root, lane, key).is_file():
            work.append((key, "install", False))
            continue
        cost = req["timeout_seconds"] / 3600 * req["hourly_usd"]
        reserve = 0.0
        if j.priority >= 8:
            for other in commands.values():
                oj = safe_request(lane, other)
                if oj.priority < 8 and states.get(oj.id, {}).get("status", "pending") == "pending":
                    reserve += other["timeout_seconds"] / 3600 * other["hourly_usd"]
        if j.priority >= 8 and not optional_fits(
            plan,
            commands,
            states,
            req,
            lane,
            {
                **native,
                "slots": limits,
                "hourly_usd": reg["hourly_usd"],
                "credit_cap_usd": cap,
                "external_commitment_usd": external,
                "metered_study_usd": rawbilling.get("metered_usd") or 0,
            },
            clock,
        ):
            continue
        if busy >= limits or spent + cost + reserve + external > cap or ops.lane_deferred(states, lane, clock):
            continue
        if reserve_local(root, lane, native, req, states, clock):
            busy += 1
            spent += cost
    write_json(root / "state.json", states)
    release = get(store, "control/terminal.json")
    if release and (
        not plan or release != {"terminal": True, "lane": lane, "plan_sha256": payload_hash(plan)}
    ):
        raise ValueError("Invalid final-evaluation release")
    snapshot = {}
    final_ready = bool(release)
    for key in commands:
        s = states.get(key)
        if not s:
            final_ready = False
            continue
        req = ops.read_json(root / "requests" / f"{key}.{s['attempt']}.json") or {
            **commands[key],
            "attempt": s["attempt"],
        }
        provider = provider_view(s)
        pub = public_state(s)
        if s["status"] == "complete":
            marker = ops.read_json(export_receipt(root, lane, key))
            if not marker or marker.get("phase") != "complete":
                work.append((key, "export", False))
                pub["status"] = "running"
                provider.pop("receipt", None)
                pub["attempts"] = [a for a in pub.get("attempts", []) if a["attempt"] != req["attempt"]]
            elif release and not export_receipt(root, lane, key, True).exists():
                work.append((key, "export", True))
            if not export_receipt(root, lane, key, True).exists():
                final_ready = False
        elif s["status"] in LIVE:
            work.append((key, "export", False))
            final_ready = False
        elif s["status"] not in ops.FAILURES:
            final_ready = False
        send(store, status_key(req), {"request_sha256": payload_hash(req), "provider": provider})
        snapshot[key] = {"request": req, "state": pub}
    safe_bill = {
        k: v
        for k, v in rawbilling.items()
        if k in ("metered_usd", "status", "as_of", "source", "matched_lines")
    }
    send(
        store,
        "control/lane-status.json",
        {
            "lane": lane,
            "at": clock.isoformat(),
            "jobs": snapshot,
            "billing": safe_bill,
            "exceptions": ops.read_json(root / "portable-state" / lane / "transfer-status.json", {}).get(
                "exceptions", []
            ),
        },
    )
    trigger_transfer(root, lane, work, states)
    if final_ready:
        send(store, "control/final-export.json", release, immutable=True)
    return final_ready


def once(root):
    cfg = ops.read_json(root / "portable.json")
    native = ops.read_json(root / "config.json")
    clock = now_utc()
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        from maxrl.lag_ops_billing import refresh

        refresh(root, {k: v for k, v in native["lanes"].items() if k in cfg["lanes"]}, clock)
        states = ops.read_json(root / "state.json", {})
        ready = {}
        errors = {}
        for lane in cfg["lanes"]:
            if lane not in LANE_SLOTS or native["lanes"][lane]["provider"] == "exchange":
                raise ValueError("Recipient config must bind only assigned native worker lanes")
            try:
                ready[lane] = run_lane(
                    root,
                    lane,
                    native["lanes"][lane],
                    store_for(cfg["stores"][lane]),
                    ops.read_json(root / "noon" / (lane + ".json")),
                    states,
                    clock,
                )
            except Exception as exc:
                errors[lane] = str(exc)
        progress = {}
        for key, state in states.items():
            if state.get("lane") not in cfg["lanes"]:
                continue
            hb = state.get("heartbeat", {})
            progress[key] = {
                "lane": state["lane"],
                "status": state["status"],
                **{k: state[k] for k in ("deferral_reason", "quota_retry_at")
                   if state["status"] == "pending" and k in state},
                "attempt": state.get("attempt"),
                "estimated_usd": state.get("accounted_usd", 0),
                **{
                    k: hb[k]
                    for k in (
                        "step",
                        "stage",
                        "progress_at",
                        "generated_responses",
                        "generated_tokens",
                        "gradient_norm",
                        "loss",
                        "validation_artifacts",
                        "hardware",
                    )
                    if k in hb
                },
            }
        write_json(
            root / "portable-summary.json",
            dict(
                at=clock.isoformat(),
                final=ready,
                exceptions=errors,
                alerts=ops.alerts(states, native["lanes"], clock),
                jobs=progress,
            ),
        )
        return not errors and bool(ready) and all(ready.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["once", "serve", "transfer"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--lane", choices=list(LANE_SLOTS))
    args = p.parse_args()
    root = args.root.resolve()
    if args.action == "transfer":
        if not args.lane:
            p.error("--lane required by transfer")
        transfer_pass(root, args.lane)
        return
    while True:
        done = once(root)
        if args.action == "once":
            problems = ops.read_json(root / "portable-summary.json", {}).get("exceptions", {})
            if problems:
                raise SystemExit("Recipient check requires attention; inspect portable-summary.json")
            break
        if done:
            break
        time.sleep(600)


if __name__ == "__main__":
    main()
