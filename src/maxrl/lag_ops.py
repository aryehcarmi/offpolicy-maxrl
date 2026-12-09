"""Plan, dispatch and supervise paired lag-window experiments from a single durable controller."""

import argparse
import fcntl
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import InitVar, asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .lag_ops_worker import code_hash, payload_hash, validate_request, write_json

EAST = ZoneInfo("America/New_York")
NOON = datetime(2026, 12, 7, 12, tzinfo=EAST)
PREFERRED = datetime(2026, 12, 8, 22, tzinfo=EAST)
CUTOFF = datetime(2026, 12, 9, 20, tzinfo=EAST)
LANES = ("m1", "m2", "m3", "a1", "a2", "a3")
PARTICIPANT_LANES = ("m3", "a2", "a3")
AWS_BACKFILL_JOBS = ("cd-103-F32", "cd-103-R2")
LATE_A3_PAIRS = (("cd-101-F32", "cd-101-R2"), ("cd-102-F32", "cd-102-R2"))
CAPS = dict(zip(LANES, (214.80, 178.11, 300.0, 120.0, 150.0, 150.0)))
COMPLETE = {"complete"}
FAILURES = {"failed", "infra_failure", "numerical_failure", "blocked", "cancelled"}
TERMINAL = COMPLETE | FAILURES
REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Job:
    id: str
    seed: int
    arm: str
    lane: str
    hours: float
    deps: tuple
    priority: int
    task: str = "countdown"
    lr: float | None = None
    # Some operator releases must follow finished workers even when an
    # intermediate checkpoint or length schedule is already usable.
    finish_after: InitVar[tuple] = ()

    def __post_init__(self, finish_after):
        # The public asdict(Job) shape is part of the original request hash.
        # Only an explicitly released queue row carries this extra barrier.
        object.__setattr__(self, "finish_after", tuple(finish_after))

    def record(self):
        row = asdict(self)
        if self.finish_after:
            row["finish_after"] = self.finish_after
        return row

    @property
    def deadline(self):
        return PREFERRED if self.finish_after else CUTOFF


def is_aws_backfill(job):
    return job.lane == "a1" and job.id in AWS_BACKFILL_JOBS


def graph(mode="standard", primary=5, efficiency=5, sorting=5):
    if mode not in {"tonight", "late", "standard", "upgrade"}:
        raise ValueError("Unknown plan")
    jobs = [Job("smoke", 0, "smoke", "m1", 3, (), 0)]
    full = mode in {"standard", "upgrade"}
    for i in range(primary):
        seed = 101 + i
        stale = ("m1", "m1", "m2", "m2", "a1")[i]
        fresh = ("a3", "a3", "a2", "a1", "a1")[i]
        prefix = f"cd-{seed}-"

        def add(arm, lane, hours, deps, priority):
            jobs.append(
                Job(
                    prefix + arm,
                    seed,
                    arm,
                    lane,
                    hours,
                    tuple(d if d == "smoke" else prefix + d for d in deps),
                    priority,
                )
            )

        # Fork and C share the six-hour line in the original budget. Replace
        # this split immediately when a retained parent or a timed replay is known.
        add("Fork", stale, 2, ["smoke"], 1)
        add("Old-probes", stale, 6, ["smoke"], 2)
        add("C", stale, 4, ["Fork"], 3)
        add("M-match", stale, 10, ["C", "Old-probes"], 4)
        add("S-match", stale, 10, ["C", "Old-probes"], 4)
        if mode != "tonight" and i < efficiency:
            add("F32", fresh, 7, ["Fork"], 5)
            add("R2", fresh, 5, ["Fork"], 6)
        if full:
            add("M-raw", stale, 10, ["Fork", "Old-probes"], 8)
            add("Refresh-once", fresh if i < 3 else "m3", 7, ["Fork"], 8)
            if i < 3 or mode == "upgrade":
                add("F160", fresh, 16, ["F32"], 8)
                add("Spend-on-training", ("m1", "m3", "m2", "m3", "m3")[i], 11, ["C", "Old-probes"], 8)
    if mode != "tonight" and sorting:
        jobs.append(Job("sort-calibrate", 62352, "Calibrate", "m3", 2, ["smoke"], 5, "sorting"))
        tuned = defaultdict(list)
        for arm in ("C", "Fresh", "SNIS"):
            for lr in (1e-6, 1e-5, 1e-4):
                key = f"sort-tune-{arm}-{lr:.0e}"
                jobs.append(Job(key, 17, arm, "m3", 1, ("sort-calibrate",), 5, "sorting", lr))
                tuned[arm].append(key)
        for i in range(sorting):
            seed = 201 + i
            for arm in ("C", "Fresh", "SNIS", "M-match", "Oracle-match", "Oracle-shuffle"):
                prefix = f"sort-{seed}-"
                deps = sum((list(ids) for ids in tuned.values()), [])
                if arm not in tuned:
                    deps.append(prefix + "C")
                jobs.append(Job(prefix + arm, seed, arm, "m3", 2, tuple(deps), 6 if i < 3 else 8, "sorting"))
    return jobs


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def bounded_number(value, minimum=0):
    value = float(value)
    if not math.isfinite(value) or value < minimum:
        raise ValueError("Invalid capacity, cost or runtime")
    return value


def forecast(jobs, lanes, states, now):
    """List schedule per verified slot and dependency, charging each unfinished job."""
    now = now.astimezone(UTC)
    spans, reservations, warnings = {}, defaultdict(float), []
    slots = {}
    for lane in LANES:
        cfg = lanes.get(lane, {})
        count = cfg.get("slots", 0)
        if type(count) is not int or count < 0:
            raise ValueError("Invalid verified slot count")
        free = max(now, datetime.fromisoformat(cfg["available_at"])) if cfg.get("available_at") else now
        slots[lane] = [free] * count
    active = {}
    for j in jobs:
        s = states.get(j.id, {})
        if s.get("status") in COMPLETE:
            spans[j.id] = (now, now)
        elif s.get("status") in FAILURES:
            warnings.append(f"{j.id}: {s['status']}")
            spans[j.id] = (None, None)
        elif s.get("status") in {"running", "submitted", "submitting"}:
            active[j.id] = j

    def hours(j, running):
        estimate = j.hours
        obs = states.get(j.id, {})
        profs = lanes.get(j.lane, {}).get("profiles", {})
        profile = profs.get(f"{j.task}/{j.arm}/{'tune' if j.lr else 'main'}", profs.get(j.arm, {}))
        measured = profile.get("worker_hours")
        if measured is not None:
            measured = bounded_number(measured, 0.00001)
            if profile.get("representative_updates", 0) >= 2 and profile.get("evaluations", 0) >= 1:
                estimate = measured
            else:
                estimate = max(estimate, measured)
        reserved = estimate * 1.2
        if obs.get("deferral_reason"):
            reserved = max(reserved, obs["deferred_timeout_seconds"] / 3600)
        if running:
            committed_end = obs.get("reserved_until")
            if committed_end:
                return max(0.0, (datetime.fromisoformat(committed_end) - now).total_seconds() / 3600)
        return reserved

    for j in sorted(active.values(), key=lambda j: (j.lane, j.id)):
        finish = now + timedelta(hours=hours(j, True))
        spans[j.id] = (now, finish)
        cfg = lanes.get(j.lane, {})
        reservations[j.lane] += hours(j, True) * bounded_number(cfg.get("hourly_usd", 0))
        if slots[j.lane]:
            idx = min(range(len(slots[j.lane])), key=slots[j.lane].__getitem__)
            if slots[j.lane][idx] > now and all(x > now for x in slots[j.lane]):
                warnings.append(f"{j.lane}: all verified slots committed")
            slots[j.lane][idx] = max(slots[j.lane][idx], finish)
        else:
            warnings.append(f"{j.lane}: active GPU with no verified slots")
    original_aws = [j.id for j in jobs if j.lane == "a1" and not is_aws_backfill(j)]
    pending = [j for j in jobs if j.id not in spans]
    while pending:
        choices = []
        for j in pending:
            # Reserve the original AWS queue first, including jobs waiting on
            # another lane. Backfill can then occupy a remaining slot.
            older = original_aws if is_aws_backfill(j) else ()
            if all(d in spans for d in (*j.deps, *j.finish_after, *older)):
                if not slots[j.lane] or any(
                    spans[d][1] is None and not dependency_ready(d, states) for d in j.deps
                ) or any(spans[d][1] is None for d in j.finish_after) or any(
                    spans[k][0] is None and states.get(k, {}).get("status") not in TERMINAL for k in older
                ):
                    choices.append((now, -1, j.seed, j.id, j, False))
                else:
                    begin = max(
                        [
                            min(slots[j.lane]),
                            *(now if dependency_ready(d, states) else spans[d][1] for d in j.deps),
                            *(spans[d][1] for d in j.finish_after),
                            *(spans[k][0] for k in older if spans[k][0] is not None),
                        ]
                    )
                    choices.append((begin, j.priority, j.seed, j.id, j, True))
        if not choices:
            raise ValueError("Cyclic or missing job dependency")
        begin, _, _, _, j, available = min(choices)
        pending.remove(j)
        if not available:
            spans[j.id] = (None, None)
            warnings.append(f"{j.id}: missing capacity or dependency")
            continue
        duration = hours(j, False)
        finish = begin + timedelta(hours=duration)
        idx = slots[j.lane].index(min(slots[j.lane]))
        slots[j.lane][idx] = finish
        rate = bounded_number(lanes[j.lane]["hourly_usd"], 0.00001)
        reservations[j.lane] += duration * rate
        spans[j.id] = (begin, finish)
    for lane, reserve in reservations.items():
        cfg = lanes[lane]
        observed = sum(
            bounded_number(s.get("accounted_usd", 0)) for s in states.values() if s.get("lane") == lane
        )
        # External commitments are those outside this queue. Metered study
        # charges can lag and include previous attempts already accounted here.
        prior = max(observed, bounded_number(cfg.get("metered_study_usd", 0)))
        available = min(CAPS[lane], bounded_number(cfg["credit_cap_usd"]))
        if prior + reserve + bounded_number(cfg.get("external_commitment_usd", 0)) > available + 1e-7:
            if lane == "m3":
                extension = {j.id for j in jobs if j.finish_after
                             and states.get(j.id, {}).get("status", "pending") == "pending"}
                if extension:
                    base = forecast([j for j in jobs if j.id not in extension], lanes, states, now)
                    base["spans"].update({key: (None, None) for key in extension})
                    base["exceptions"].append("Sorting extension exceeds available funds behind the protected work")
                    return base
            if lane == "a1":
                deferred = {j.id for j in jobs if is_aws_backfill(j)
                            and states.get(j.id, {}).get("status", "pending") == "pending"}
                if deferred:
                    base = forecast([j for j in jobs if j.id not in deferred], lanes, states, now)
                    base["spans"].update({key: (None, None) for key in deferred})
                    base["exceptions"].append("AWS backfill exceeds available funds behind the original queue")
                    return base
            warnings.append(f"{lane}: insufficient remaining funds for committed jobs")
    finish = max((span[1] for span in spans.values() if span[1]), default=now)
    return {"finish": finish, "spans": spans, "reserved_usd": dict(reservations), "exceptions": warnings}


def apply_observations(lanes, states):
    """Update per-arm worker-hour projections from generation, SGD, I/O and evaluation wall times."""
    from copy import deepcopy

    lanes = deepcopy(lanes)
    all_jobs = {j.id: j for j in graph("upgrade")}
    profiles = defaultdict(list)
    for key, s in states.items():
        j = all_jobs.get(key)
        if j is None or s.get("lane") not in lanes:
            continue
        hb = s.get("heartbeat", {})
        recent = hb.get("recent_steps", [])
        if j.arm in {"Fork", "Calibrate", "Old-probes", "smoke"} or not recent:
            continue
        timing = hb.get("stage_timings", {})
        vals = [
            sum(
                bounded_number(r.get(k, 0))
                for k in ("generation_seconds", "backward_seconds", "checkpoint_seconds")
            )
            for r in recent
        ]
        n = 32 if j.task == "countdown" or j.lr else 64
        if j.arm == "R2":
            n = 64
        if j.arm == "F160":
            n = 128
        validation = bounded_number(timing.get("validation_seconds", 0))
        test = bounded_number(timing.get("test_seconds", validation * (1 if j.task == "sorting" else 4)))
        evaluations = 3 if j.lr is not None else 4
        transfer = bounded_number(hb.get("transfer_seconds", 0))
        # Count startup, fork reload, validation and transfer costs independently from step time.
        seconds = (
            max(vals) * n
            + validation * evaluations
            + (0 if j.lr else test)
            + transfer
            + bounded_number(hb.get("setup_seconds", 0))
        )
        observations = dict(
            worker_hours=seconds / 3600, representative_updates=len(recent), evaluations=int(validation > 0)
        )
        if observations["worker_hours"] > 0:
            profiles[(s["lane"], j.task, j.arm, j.lr is not None)].append(observations)
    for (lane, task, arm, tune), observations in profiles.items():
        k = f"{task}/{arm}/{'tune' if tune else 'main'}"
        lanes[lane].setdefault("profiles", {})[k] = max(observations, key=lambda x: x["worker_hours"])
    return lanes


def protected_queue(lanes, states, now, *, committed=(), admit_lanes=None):
    """Keep commissioned work and admit feasible prespecified blocks on verified lanes."""
    fixed = {j.id: j for j in committed}
    ordered = [fixed.get(j.id, j) for j in graph("upgrade")]
    by_id = {j.id: j for j in ordered}
    selected = set(fixed)

    def include(key, target):
        if key in target:
            return
        target.add(key)
        for dep in by_id[key].deps:
            include(dep, target)

    for key, state in states.items():
        if admit_lanes is None and key in by_id and (
            state.get("started_at")
            or state.get("deferral_reason")
            or state.get("remote_authorized")
            or state.get("attempts")
            or state.get("status")
            in {
                "submitted",
                "submitting",
                "running",
                "complete",
                "failed",
                "infra_failure",
                "numerical_failure",
                "cancelled",
            }
        ):
            include(key, selected)

    def ordered_jobs(ids):
        return [j for j in ordered if j.id in ids]

    schedule = forecast(ordered_jobs(selected), lanes, states, now)
    protected = graph("late", sorting=3)
    blocks = [["smoke"]]
    # Preserve paired arms in each routable seed block. A missing account does
    # not consume capacity or stop an independent seed on a verified account.
    for arms in ({"Fork", "Old-probes", "C", "M-match", "S-match"}, {"F32", "R2"}):
        for seed in range(101, 106):
            blocks.append([j.id for j in protected if j.seed == seed and j.arm in arms])
    for seed in range(201, 204):
        blocks.append([j.id for j in protected if j.task == "sorting" and j.seed == seed])
    for block in blocks:
        candidate = set(selected)
        for key in block:
            include(key, candidate)
        extra = candidate - selected
        if not extra:
            continue
        if admit_lanes is not None and any(by_id[k].lane not in admit_lanes for k in extra):
            continue
        if any(not lanes.get(by_id[k].lane, {}).get("slots") for k in extra):
            continue
        proposed = forecast(ordered_jobs(candidate), lanes, states, now)
        if any(proposed["spans"][k][1] is None or proposed["spans"][k][1] > CUTOFF for k in extra):
            continue
        # An inherited failure or unavailable lane remains visible without
        # invalidating feasible work elsewhere. Never displace a previously
        # feasible reservation past the cutoff or oversubscribe its funds.
        if any(
            end is not None
            and end <= CUTOFF
            and (proposed["spans"][k][1] is None or proposed["spans"][k][1] > CUTOFF)
            for k, (_, end) in schedule["spans"].items()
        ):
            continue
        used_lanes = {by_id[k].lane for k in extra}
        if any(
            msg.startswith(tuple(lane + ": insufficient" for lane in used_lanes))
            for msg in proposed["exceptions"]
        ):
            continue
        selected, schedule = candidate, proposed
    return ordered_jobs(selected), schedule


def choose(lanes, states, now):
    plans = ["upgrade", "standard"] if now < NOON + timedelta(days=1) else []
    for mode in plans:
        jobs = graph(mode)
        schedule = forecast(jobs, lanes, states, now)
        cutoff = PREFERRED if mode == "upgrade" else CUTOFF
        if not schedule["exceptions"] and schedule["finish"] <= cutoff:
            return mode, jobs, schedule
    jobs, schedule = protected_queue(lanes, states, now)
    return ("late" if jobs else "unavailable"), jobs, schedule


def capacity_evidence(root, lanes):
    waiting = []
    for lane in LANES:
        evidence = read_json(root / "noon" / (lane + ".json"), {})
        status = evidence.get("status")
        cfg = lanes.get(lane, {})
        if lane not in PARTICIPANT_LANES and cfg.get("slots", 0) > 0:
            continue
        if status == "verified" and type(evidence.get("slots")) is int and evidence["slots"] > 0:
            # A probe can complete between loading the config and taking the lock.
            # Bind to the lower value if the two snapshots disagree.
            cfg["slots"] = min(cfg.get("slots", 0), evidence["slots"])
            if cfg["slots"] > 0:
                continue
        # No provider verification means zero usable slots. An explicit negative
        # check resolves this lane for arbitration as soon as that check arrives.
        cfg["slots"] = 0
        if status != "unavailable":
            waiting.append(lane)
    return waiting


def noon_exceptions(root, lanes, states, now):
    if now < NOON:
        return []
    issues = []
    for lane in PARTICIPANT_LANES:
        receipt = read_json(root / "noon" / (lane + ".json"), {})
        checked_at = receipt.get("verified_at")
        times = []
        for s in states.values():
            if s.get("lane") != lane:
                continue
            # Worker heartbeats and receipts carry the provider's actual start
            # time, including completed attempts before a retry. A hub mailbox
            # handle or a local pre-submit reservation does not attest a start.
            worker_times = [
                row["started_at"]
                for row in [s.get("heartbeat", {}), *s.get("attempts", [])]
                if row.get("started_at")
            ]
            if (
                not worker_times
                and s.get("started_at")
                and str(s.get("handle", "")).startswith(("i-", "fc-"))
            ):
                worker_times.append(s["started_at"])
            times.extend(datetime.fromisoformat(value) for value in worker_times)
        if times and min(times) <= NOON:
            continue
        if times:
            reason = "first confirmed worker start was after the deadline"
        elif receipt.get("status") == "verified" and checked_at and datetime.fromisoformat(checked_at) > NOON:
            reason = "capacity was first verified after the deadline"
        elif lanes.get(lane, {}).get("slots"):
            reason = "verified capacity has no confirmed worker start by the deadline"
        else:
            reason = "capacity unavailable" if receipt.get("status") == "unavailable" else "no verified slots"
        issues.append(f"{lane}: missed noon start; {reason}")
    return issues


def late_admission_approved(root, selection_sha, lane, fingerprint):
    if lane != "a3" or not fingerprint:
        return False
    return read_json(root / "late-admission" / "a3.json") == {
        "lane": lane, "selection_sha256": selection_sha, "account_fingerprint": fingerprint,
        "jobs": [job for pair in LATE_A3_PAIRS for job in pair],
    }


def complete_late_a3_pairs(ids):
    first, second = LATE_A3_PAIRS
    return tuple(ids) in (first, second, first + second)


def _prior_selection_rows(root, selected):
    rows = list(selected.get("jobs", ()))
    for lane in PARTICIPANT_LANES:
        addition = read_json(root / "capacity-additions" / (lane + ".json"))
        if addition is None:
            continue
        extra = addition["jobs"]
        if (
            addition["selection_sha256"] != payload_hash(selected)
            or addition["lane"] != lane
            or any(job["lane"] == lane for job in rows)
            or not extra or any(job["lane"] != lane for job in extra)
        ):
            raise ValueError(f"{lane}: capacity addition conflicts with original selection")
        rows.extend(extra)
    backfill = read_json(root / "aws-backfill.json")
    if backfill is not None:
        expected = {"selection_sha256": payload_hash(selected), "from_lane": "a2", "to_lane": "a1",
                    "jobs": list(AWS_BACKFILL_JOBS)}
        if backfill != expected or any(j["lane"] == "a2" or j["id"] in AWS_BACKFILL_JOBS for j in rows):
            raise ValueError("AWS backfill conflicts with the frozen allocation")
        ids = {j["id"] for j in rows}
        for j in graph("late"):
            if j.id in AWS_BACKFILL_JOBS:
                if not ids.issuperset(j.deps):
                    raise ValueError("AWS backfill is missing its original prerequisites")
                rows.append({**j.record(), "lane": "a1"})
    return rows


def sorting_extension_jobs():
    return [j for j in graph("upgrade") if j.task == "sorting" and j.seed in (204, 205)]


def sorting_extension_receipt(root, selected, prior_plan_sha256):
    """Bind the two complete prespecified sorting blocks to the prior private lane plan."""
    return _sorting_extension_receipt(selected, _prior_selection_rows(root, selected), prior_plan_sha256)


def _sorting_extension_receipt(selected, rows, prior_plan_sha256):
    if not isinstance(prior_plan_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", prior_plan_sha256):
        raise ValueError("Missing prior m3 plan digest")
    prior = [row["id"] for row in rows if row["lane"] == "m3"]
    expected = [j.id for j in graph("late", sorting=3) if j.lane == "m3"]
    extra = [j.id for j in sorting_extension_jobs()]
    if prior != expected or set(extra).intersection(row["id"] for row in rows):
        raise ValueError("Sorting extension conflicts with earlier assignments")
    return {
        "lane": "m3", "selection_sha256": payload_hash(selected), "prior_order": prior,
        "jobs": extra, "prior_plan_sha256": prior_plan_sha256, "finish_by": PREFERRED.isoformat(),
    }


def effective_selection(root, selected):
    """Read the original selection and its authorized additions in submission order."""
    rows = _prior_selection_rows(root, selected)
    extension = read_json(root / "sorting-extension-m3.json")
    if extension is not None:
        if not isinstance(extension, dict):
            raise ValueError("Invalid sorting extension release")
        expected = _sorting_extension_receipt(selected, rows, extension.get("prior_plan_sha256"))
        if extension != expected:
            raise ValueError("Sorting extension differs from the paired release")
        rows.extend({**j.record(), "finish_after": expected["prior_order"]} for j in sorting_extension_jobs())
    return {**selected, "jobs": rows} if len(rows) != len(selected.get("jobs", ())) else selected


def recovered_queue(root, frozen, lanes, states, now, dispatch):
    jobs = [Job(**j) for j in effective_selection(root, frozen)["jobs"]]
    occupied = {j.lane for j in jobs}
    for j in jobs:
        if is_aws_backfill(j):
            occupied.add("a2")
            if states.get(j.id, {}).get("lane") not in (None, "a1"):
                raise ValueError(f"{j.id}: already assigned on another account")
    verified = {}
    if frozen.get("mode") in {"late", "unavailable"} and frozen.get("at") and now < CUTOFF:
        frozen_at = datetime.fromisoformat(frozen["at"])
        for lane in PARTICIPANT_LANES:
            if lane in occupied or not lanes.get(lane, {}).get("slots"):
                continue
            receipt = read_json(root / "noon" / (lane + ".json"), {})
            if receipt.get("status") == "verified" and receipt.get("verified_at"):
                checked = datetime.fromisoformat(receipt["verified_at"])
                if not frozen_at < checked <= now:
                    continue
                if checked > NOON:
                    seen = receipt.get("seen_at")
                    if (
                        not seen or not now - timedelta(minutes=30) <= datetime.fromisoformat(seen) <= now
                        or now - checked > timedelta(minutes=30)
                        or not late_admission_approved(
                            root, payload_hash(frozen), lane, receipt.get("account_fingerprint")
                        )
                    ):
                        continue
                verified[lane] = receipt
    if verified and not read_json(root / "summary.json", {}).get("terminal"):
        candidates, _ = protected_queue(
            lanes, states, now, committed=jobs, admit_lanes=verified
        )
        for lane, receipt in verified.items():
            extra = [j for j in candidates if j.lane == lane]
            if not extra:
                continue
            checked = receipt["verified_at"]
            identity = {}
            if datetime.fromisoformat(checked) > NOON:
                pair_ids = [j.id for j in extra]
                if not complete_late_a3_pairs(pair_ids) or any(
                    states.get(k, {}).get("lane") not in (None, lane) for k in pair_ids
                ):
                    raise ValueError("Late admission conflicts with the paired AWS allocation")
                identity = {"account_fingerprint": receipt["account_fingerprint"]}
            if dispatch:
                # tick holds the controller lock. Existing lanes, requests and
                # the selection digest accepted by the remote kits stay fixed.
                write_json(root / "capacity-additions" / (lane + ".json"), {
                    "lane": lane, "verified_at": checked, "selection_sha256": payload_hash(frozen),
                    "jobs": [j.record() for j in extra], **identity,
                })
            jobs.extend(extra)
    return jobs, forecast(jobs, lanes, states, now)


def select_queue(root, lanes, states, now, *, dispatch=False):
    awaiting = capacity_evidence(root, lanes)
    frozen = read_json(root / "selected.json")
    if frozen:
        jobs, schedule = recovered_queue(root, frozen, lanes, states, now, dispatch)
        return frozen["mode"], jobs, schedule, awaiting
    if now < NOON and awaiting:
        jobs, schedule = protected_queue(lanes, states, now)
        return "preplan", jobs, schedule, awaiting
    mode, jobs, schedule = choose(lanes, states, now)
    return mode, jobs, schedule, awaiting


def apply_billing(lanes, billing):
    for k, bill in billing.get("accounts", {}).items():
        if k in lanes and bill.get("metered_usd") is not None:
            lanes[k]["metered_study_usd"] = max(lanes[k].get("metered_study_usd", 0), bill["metered_usd"])


def dependency_ready(key, states):
    state = states.get(key, {})
    if state.get("status") in COMPLETE:
        return True
    heartbeat = state.get("heartbeat", {})
    if key.endswith("-C"):
        return bool(heartbeat.get("schedule_ready"))
    if key.endswith("-F32"):
        return bool(heartbeat.get("continuation_ready"))
    return False


def readiness(j, states, lanes, now):
    return (
        all(dependency_ready(d, states) for d in j.deps)
        and all(states.get(d, {}).get("status") in COMPLETE for d in j.finish_after)
        and states.get(j.id, {}).get("status", "pending") == "pending"
        and lanes.get(j.lane, {}).get("slots", 0) > 0
    )


def observe_old_probe_progress(state, heartbeat):
    """Use shard boundaries emitted by the worker, independently of the polling cadence."""
    stage = heartbeat.get("stage")
    if stage not in ("sampling-old-probes", "old-probe-bank-ready"):
        return
    if heartbeat.get("attempt") != state["attempt"] or not heartbeat.get("progress_at"):
        return
    step = heartbeat.get("step")
    if type(step) is not int or not 1 <= step <= 32:
        return
    completed = step - 1 if stage == "sampling-old-probes" else step
    current = datetime.fromisoformat(heartbeat["progress_at"])
    prior = state.get("old_probe_progress", {})
    duration = None
    if prior.get("attempt") == state["attempt"]:
        shards = completed - prior["completed"]
        seconds = (current - datetime.fromisoformat(prior["progress_at"])).total_seconds()
        if shards <= 0 or seconds <= 0:
            return
        # Several shards may finish between polls. Use the interval per shard,
        # retaining the slower observation when a later interval masks variation.
        duration = max(prior.get("seconds_per_shard") or 0, seconds / shards)
    state["old_probe_progress"] = {
        "attempt": state["attempt"],
        "completed": completed,
        "progress_at": current.isoformat(),
        "seconds_per_shard": duration,
    }


def alerts(states, lanes, now):
    problems = []
    for key, s in states.items():
        status = s["status"]
        if s.get("control_error"):
            problems.append(f"{key}: {s['control_error']}")
        if status in FAILURES or status == "submitting":
            problems.append(f"{key}: {status}")
        if status in {"running", "submitted"}:
            hb = s.get("heartbeat", {})
            timing = s.get("old_probe_progress", {})
            if (
                key.endswith("-Old-probes")
                and timing.get("attempt") == s.get("attempt")
                and "progress_at" in timing
            ):
                progress = datetime.fromisoformat(timing["progress_at"])
                duration = timing.get("seconds_per_shard") or 0
            else:
                progress = datetime.fromisoformat(hb.get("progress_at", s["started_at"]))
                duration = hb.get("stage_seconds") or 0
            threshold = max(1800, 3 * float(duration))
            if (now - progress).total_seconds() > threshold:
                problems.append(f"{key}: no progress for more than {threshold / 60:g} minutes")
            if any(
                not math.isfinite(float(hb[k])) for k in ("loss", "gradient_norm") if hb.get(k) is not None
            ):
                problems.append(f"{key}: nonfinite training signal")
    return problems


def lookup_manifest(config, job, *, check_transfer=True):
    binding = config.get("bindings", {}).get(job.id)
    if binding is None:
        return None
    if check_transfer:
        for required in binding.get("requires_transfer", []):
            path = Path(required)
            if is_aws_backfill(job) and path.parts[-3:] == ("ready", "a2", job.id + ".json"):
                path = path.parent.parent / "a1" / path.name
            if not path.is_file():
                return None
    if job.arm == "smoke":
        return {k: binding[k] for k in ("checkpoint", "rows") if k in binding}
    manifest = json.loads(Path(binding["path"]).read_text())
    if payload_hash(manifest) != binding["sha256"]:
        raise ValueError(f"{job.id}: manifest digest mismatch")
    for key in ("task", "arm", "seed"):
        if manifest[key] != getattr(job, key):
            raise ValueError(f"{job.id}: manifest {key} conflicts with DAG")
    if manifest.get("lr") != job.lr and job.task == "sorting":
        raise ValueError(f"{job.id}: tuning grid mismatch")
    if manifest["base_commit"] != config["base_commit"]:
        raise ValueError(f"{job.id}: source revision mismatch")
    return {"manifest": manifest}


def adapter(action, lane, path):
    provider = lane["provider"]
    env = os.environ.copy()
    if provider == "exchange":
        from scripts.lag_portable_control import remote_adapter

        return remote_adapter(action, lane, path)
    if provider == "modal":
        env["MODAL_PROFILE"] = lane["profile"]
        cmd = [lane["modal_python"], "-m", "scripts.lag_ops_modal", action, "--request", str(path)]
    elif provider == "aws":
        cmd = [
            sys.executable,
            "-m",
            "maxrl.lag_ops_aws",
            action,
            "--request",
            str(path),
            "--config",
            lane["aws_config"],
        ]
    else:
        raise ValueError("Unknown backend")
    process = subprocess.run(cmd, env=env, cwd=REPO, capture_output=True, text=True, check=True, timeout=120)
    return json.loads(process.stdout.strip().splitlines()[-1])


def reconcile(root, states, config, *, only_lane=None):
    for key, s in states.items():
        if only_lane is not None and s.get("lane") != only_lane:
            continue
        if config["lanes"].get(s.get("lane"), {}).get("provider") == "exchange":
            continue
        if s["status"] not in {"submitted", "submitting", "running"}:
            continue
        req = root / "requests" / f"{key}.{s['attempt']}.json"
        try:
            result = adapter("status", config["lanes"][s["lane"]], req)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            s["control_error"] = f"Provider status unavailable ({type(exc).__name__})"
            write_json(root / "state.json", states)
            continue
        s.pop("control_error", None)
        receipt = result.get("receipt")
        if result.get("status"):
            if key.endswith("-Old-probes"):
                # A running job may predate this controller. Seed the first
                # interval with its already persisted heartbeat before replacing it.
                if not s.get("old_probe_progress"):
                    observe_old_probe_progress(s, s.get("heartbeat", {}))
                observe_old_probe_progress(s, result["status"])
            s["heartbeat"] = result["status"]
        if receipt:
            if receipt["request_sha256"] != payload_hash(read_json(req)) or receipt["job"] != key:
                raise ValueError(f"{key}: receipt identity mismatch")
            s["attempts"] = [*s.get("attempts", []), receipt]
            s.update(status=receipt["status"], accounted_usd=sum(r["estimated_usd"] for r in s["attempts"]))
        elif result.get("alive") is False:
            s["status"] = "infra_failure" if result.get("infrastructure_failure") else "failed"
            req_data = read_json(req)
            # A missing receipt can hide final metering. Keep the full reservation charged
            # until the billing export settles this attempt.
            worst = req_data["timeout_seconds"] / 3600 * req_data["hourly_usd"] if req_data else 0
            entry = dict(
                job=key,
                attempt=s["attempt"],
                status=s["status"],
                estimated_usd=worst,
                accounting="reserved; missing final provider receipt",
            )
            s["attempts"] = [*s.get("attempts", []), entry]
            s["accounted_usd"] = sum(r["estimated_usd"] for r in s["attempts"])
            if s["status"] == "infra_failure" and s["attempt"] == 1 and result.get("verified_checkpoint"):
                s.update(status="pending", attempt=2, resume_checkpoint_sha256=result["verified_checkpoint"])

        elif result.get("handle"):
            s["handle"] = result["handle"]
            if result.get("status"):
                s["accounted_usd"] = (
                    sum(r["estimated_usd"] for r in s.get("attempts", [])) + result["status"]["estimated_usd"]
                )
                s["status"] = "running"
            else:
                s["status"] = "submitted"
        # A lost dispatch reply is ambiguous. Do not resubmit before reconciling a claim.
        write_json(root / "state.json", states)


def defer_submission(state, request, reason, now):
    if reason not in {"VcpuLimitExceeded", "InsufficientInstanceCapacity"}:
        raise ValueError("Unrecognized provider deferral")
    for field in ("started_at", "reserved_until", "handle", "control_error"):
        state.pop(field, None)
    state.update(
        status="pending",
        deferral_reason=reason,
        deferred_timeout_seconds=request["timeout_seconds"],
        quota_retry_at=(now + timedelta(minutes=10)).isoformat(),
    )


def lane_deferred(states, lane, now):
    return any(
        s.get("lane") == lane and s.get("quota_retry_at") and datetime.fromisoformat(s["quota_retry_at"]) > now
        for s in states.values()
    )


def reserve_and_submit(root, config, states, j, now, hours, binding):
    lane = config["lanes"][j.lane]
    s = states.setdefault(j.id, {"attempt": 1, "attempts": []})
    ceiling = 86400 - 120
    timeout = min(ceiling, math.ceil(hours * 3600))
    if timeout < hours * 3600 or now + timedelta(seconds=timeout) > j.deadline:
        return False
    request = {
        "job": j.id,
        "attempt": s["attempt"],
        "code_sha256": lane.get("code_sha256", config["code_sha256"]),
        "hourly_usd": lane["hourly_usd"],
        "finish_by": j.deadline.isoformat(),
        "timeout_seconds": timeout,
        **binding,
    }
    validate_request(request)
    path = root / "requests" / f"{j.id}.{s['attempt']}.json"
    if s.get("deferral_reason"):
        prior = read_json(path)
        if not prior or {**request, "timeout_seconds": prior["timeout_seconds"]} != prior:
            raise ValueError("Previously deferred request no longer matches its binding")
        if prior["timeout_seconds"] > timeout:
            return False  # The current forecast must cover the full immutable request.
        request = prior
        timeout = request["timeout_seconds"]
    else:
        write_json(path, request)
    for field in ("deferral_reason", "deferred_timeout_seconds", "quota_retry_at"):
        s.pop(field, None)
    s.pop("heartbeat", None)
    s.pop("old_probe_progress", None)
    s.pop("handle", None)
    s.update(
        status="submitting",
        lane=j.lane,
        started_at=now.isoformat(),
        reserved_until=(now + timedelta(seconds=timeout)).isoformat(),
    )
    write_json(root / "state.json", states)
    try:
        result = adapter("submit", lane, path)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        # Keep the reservation on an ambiguous provider response. Other lanes can proceed.
        s["control_error"] = f"Submission outcome unknown ({type(exc).__name__})"
        write_json(root / "state.json", states)
        return False
    if result.get("deferred"):
        defer_submission(s, request, result["deferred"], now)
        write_json(root / "state.json", states)
        return False
    s.update(status="submitted", handle=result["handle"])
    write_json(root / "state.json", states)
    return True


def tick(root, config, *, dispatch=False):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = datetime.now(UTC)
        states = read_json(root / "state.json", {})
        portable = any(c.get("provider") == "exchange" for c in config["lanes"].values())
        portable_issues = []
        if portable:
            from scripts import lag_portable_control as exchange

            portable_issues = exchange.sync_hub(root, config, states)
        reconcile(root, states, config)
        lanes = apply_observations(config["lanes"], states)
        from .lag_ops_billing import refresh

        billing = refresh(root, lanes, now)
        apply_billing(lanes, billing)
        mode, jobs, _, awaiting_capacity = select_queue(root, lanes, states, now, dispatch=dispatch)
        if dispatch and mode != "preplan" and not (root / "selected.json").exists():
            write_json(
                root / "selected.json",
                {"mode": mode, "jobs": [j.record() for j in jobs], "at": now.isoformat()},
            )
        for j in jobs:
            prior = states.get(j.id, {})
            if (
                prior.get("status") == "blocked"
                and prior.get("reason", "").startswith("failed prerequisites:")
                and all(states.get(d, {}).get("status") not in FAILURES for d in (*j.deps, *j.finish_after))
            ):
                states[j.id] = {**prior, "status": "pending", "lane": j.lane,
                                "attempt": prior.get("attempt") or 1, "attempts": prior.get("attempts", [])}
                states[j.id].pop("reason", None)
            if states.get(j.id, {}).get("status", "pending") != "pending":
                continue
            failed = [
                d
                for d in j.deps
                if states.get(d, {}).get("status") in FAILURES and not dependency_ready(d, states)
            ]
            failed.extend(d for d in j.finish_after if states.get(d, {}).get("status") in FAILURES and d not in failed)
            if failed or now >= j.deadline:
                states[j.id] = {
                    **prior,
                    "status": "blocked",
                    "lane": j.lane,
                    "attempt": prior.get("attempt", 0),
                    "reason": "failed prerequisites: " + ", ".join(failed) if failed else "training cutoff",
                }
        write_json(root / "state.json", states)
        schedule = forecast(jobs, lanes, states, now)
        if dispatch and portable and (root / "selected.json").is_file():
            portable_issues += exchange.publish_plans(root, config, states, jobs, schedule)
        problems = alerts(states, lanes, now) + portable_issues + noon_exceptions(root, lanes, states, now)
        if schedule["finish"] > CUTOFF:
            problems.append("Conservative forecast exceeds training cutoff")
        active = defaultdict(int)
        for s in states.values():
            if s["status"] in {"submitting", "running", "submitted"}:
                active[s["lane"]] += 1
        ready, waiting = [], []
        for j in jobs:
            if is_aws_backfill(j) and any(
                states.get(older.id, {}).get("status", "pending") in {"pending", "blocked", "submitting"}
                for older in jobs if older.lane == "a1" and not is_aws_backfill(older)
            ):
                continue
            if lanes.get(j.lane, {}).get("provider") == "exchange":
                # The recipient owns verified retries under the original request
                # and all local dependency/slot admission once its plan is frozen.
                state = states.get(j.id, {})
                if (state.get("attempt", 1) > 1 or state.get("remote_authorized")
                        or (root / "selected.json").is_file()):
                    continue
            if lane_deferred(states, j.lane, now):
                continue
            if any(s.get("control_error") and s.get("lane") == j.lane for s in states.values()):
                continue
            if not readiness(j, states, lanes, now):
                continue
            start, end = schedule["spans"].get(j.id, (None, None))
            cfg = lanes[j.lane]
            if not start or not end or start > now or end > j.deadline or active[j.lane] >= cfg["slots"]:
                continue
            if any(w.startswith(j.lane + ": insufficient") for w in schedule["exceptions"]):
                problems.append(f"{j.id}: funds reserved for the planned queue exceed verified cap")
                continue
            binding = lookup_manifest(config, j)
            aws = (
                read_json(cfg["aws_config"], {})
                if cfg.get("provider") == "aws" and cfg.get("aws_config")
                else {}
            )
            if aws.get("s3_workspace") and not (root / "ready" / j.lane / f"{j.id}.json").is_file():
                binding = None
            if binding is None:
                waiting.append(j.id)
                continue
            if mode == "preplan" and j.priority >= 8:
                continue
            if j.priority >= 8 and (schedule["finish"] > CUTOFF or schedule["exceptions"]):
                continue
            ready.append(j.id)
            if dispatch and reserve_and_submit(
                root, config, states, j, now, (end - start).total_seconds() / 3600, binding
            ):
                active[j.lane] += 1
        terminal = (
            mode != "preplan"
            and (root / "selected.json").is_file()
            and all(states.get(j.id, {}).get("status") in TERMINAL for j in jobs)
        )
        if terminal and portable:
            try:
                awaiting_exports = exchange.final_releases(config, jobs)
                if awaiting_exports:
                    terminal = False
                    waiting.extend(lane + " final report" for lane in awaiting_exports)
            except Exception as exc:
                terminal = False
                problems.append(f"Unable to release final exports: {exc}")
        summary = dict(
            at=now.isoformat(),
            mode=mode,
            terminal=terminal,
            finish=schedule["finish"].isoformat(),
            ready=ready,
            missing_bindings=waiting,
            awaiting_capacity=awaiting_capacity,
            exceptions=sorted(set(problems + schedule["exceptions"])),
            profiles={k: v.get("profiles", {}) for k, v in lanes.items()},
            reservations_usd=schedule["reserved_usd"],
            jobs={
                k: {
                    f: v
                    for f, v in s.items()
                    if f
                    in (
                        "lane",
                        "status",
                        "handle",
                        "accounted_usd",
                        "heartbeat",
                        "old_probe_progress",
                        "attempt",
                    )
                    or (s["status"] == "pending" and f in ("deferral_reason", "quota_retry_at"))
                }
                for k, s in states.items()
            },
        )
        for j in jobs:
            if j.finish_after:
                summary["jobs"].setdefault(j.id, {"status": "pending", "lane": j.lane})
        write_json(root / "summary.json", summary)
        return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "tick", "dispatch", "verify", "graph", "retry", "retry-source"])
    p.add_argument("--root", type=Path, default=REPO.parent / "lag-window-artifacts" / "controller")
    p.add_argument("--config", type=Path)
    p.add_argument("--mode", choices=["tonight", "late", "standard", "upgrade"], default="standard")
    p.add_argument("--job")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-sha256")
    p.add_argument("--index", type=Path)
    args = p.parse_args()
    if args.action == "graph":
        print(
            json.dumps(
                [j.record() for j in graph(args.mode, sorting=3 if args.mode == "late" else 5)], indent=2
            )
        )
        return
    config = read_json(args.config or args.root / "config.json")
    if not config:
        p.error("Provide a verified account and artifact config")
    if args.action == "plan":
        now = datetime.now(UTC)
        states = read_json(args.root / "state.json", {})
        lanes = apply_observations(config["lanes"], states)
        for lane, cfg in lanes.items():
            if cfg.get("provider") != "exchange":
                continue
            cached = read_json(args.root / "noon" / (lane + ".json"), {})
            seen = cached.get("seen_at") or cached.get("verified_at")
            if (
                cached.get("status") == "verified"
                and seen
                and now - datetime.fromisoformat(seen) <= timedelta(minutes=30)
            ):
                cfg.update({
                    k: cached[k]
                    for k in ("slots", "hourly_usd", "credit_cap_usd", "external_commitment_usd")
                    if cached.get(k) is not None
                })
            else:
                cfg["slots"] = 0
        apply_billing(lanes, read_json(args.root / "billing.json", {}))
        mode, jobs, schedule, awaiting = select_queue(args.root, lanes, states, now)
        schedule["exceptions"] += noon_exceptions(args.root, lanes, states, now)
        output = dict(mode=mode, jobs=[j.record() for j in jobs], awaiting_capacity=awaiting, **schedule)
        print(json.dumps(output, default=str, indent=2))
    elif args.action == "verify":
        for j in graph("upgrade"):
            if j.id in config.get("bindings", {}):
                lookup_manifest(config, j, check_transfer=False)
        release_file = args.root / "release.path"
        default_release = Path(release_file.read_text().strip()) if release_file.exists() else REPO
        if code_hash(default_release) != config["code_sha256"]:
            raise ValueError("Deployed integration release hash mismatch")
        for lane, settings in config["lanes"].items():
            if settings.get("code_sha256") and settings["code_sha256"] != config["code_sha256"]:
                pinned = Path(
                    settings.get("release_path", args.root.parent / "releases" / settings["code_sha256"])
                )
                if code_hash(pinned) != settings["code_sha256"]:
                    raise ValueError(f"Deployed {lane} release hash mismatch")
        print("Verified bound manifests and integration code")
    elif args.action == "retry-source":
        if not args.job:
            p.error("--job is required")
        index = args.index or args.root.parent / "inventory/sources.json"
        with (args.root / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            states = read_json(args.root / "state.json")
            state = states[args.job]
            if state["attempt"] != 1 or state["status"] == "numerical_failure":
                raise ValueError("Only initial infrastructure failures can retry")
            path = args.root / "requests" / f"{args.job}.1.json"
            lane = config["lanes"][state["lane"]]
            if lane["provider"] != "modal":
                raise ValueError("This repair is specific to Modal Volume stage publication")
            stops = args.root / "volume-io-cancellations.json"
            extra = ["--cancellations", str(stops)] if stops.exists() else []
            proc = subprocess.run(
                [
                    lane["modal_python"],
                    "-m",
                    "scripts.lag_ops_modal",
                    "verify-source",
                    "--request",
                    str(path),
                    "--index",
                    str(index),
                    *extra,
                ],
                cwd=REPO,
                env={**os.environ, "MODAL_PROFILE": lane["profile"]},
                check=True,
                text=True,
                capture_output=True,
                timeout=1000,
            )
            evidence = json.loads(proc.stdout.strip().splitlines()[-1])
            if evidence["request_sha256"] != payload_hash(read_json(path)):
                raise ValueError("Verified source does not match the failed request")
            if evidence.get("cancellation"):
                stop = evidence["cancellation"]
                if stop["handle"] != state["handle"]:
                    raise ValueError("Wrong cancelled handle")
                started = evidence["started"]
                hours = (
                    datetime.fromisoformat(stop["cancelled_at"])
                    - datetime.fromisoformat(started["started_at"])
                ).total_seconds() / 3600
                if not 0 <= hours <= 24:
                    raise ValueError("Invalid measured GPU duration")
                result = {
                    **started,
                    "finished_at": stop["cancelled_at"],
                    "gpu_hours": hours,
                    "estimated_usd": hours * started["hourly_usd"],
                    "status": "infra_failure",
                    "handle": stop["handle"],
                    "error": "Preventive cancellation after the identical Volume publication error in the paired fork",
                }
            else:
                result = adapter("status", lane, path)["receipt"]
                if result["status"] not in ("failed", "infra_failure"):
                    raise ValueError("Missing eligible terminal receipt")
            state["attempts"] = [a for a in state["attempts"] if a["attempt"] != 1] + [result]
            state.update(
                status="pending",
                attempt=2,
                source_recovery=evidence,
                accounted_usd=sum(a["estimated_usd"] for a in state["attempts"]),
            )
            write_json(args.root / "state.json", states)
            print(json.dumps(evidence))
    elif args.action == "retry":
        import hashlib

        if not args.job or not args.checkpoint or not args.checkpoint_sha256:
            p.error("Retry requires an infrastructure failure and a verified checkpoint manifest")
        if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != args.checkpoint_sha256:
            raise ValueError("Checkpoint digest mismatch")
        with (args.root / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            states = read_json(args.root / "state.json")
            state = states[args.job]
            if state["status"] != "infra_failure" or state["attempt"] != 1:
                raise ValueError("Only the first infrastructure failure can be retried")
            state.update(status="pending", attempt=2, resume_checkpoint_sha256=args.checkpoint_sha256)
            write_json(args.root / "state.json", states)
    else:
        print(json.dumps(tick(args.root, config, dispatch=args.action == "dispatch"), indent=2))


if __name__ == "__main__":
    main()
