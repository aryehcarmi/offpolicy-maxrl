from datetime import timedelta

import pytest

from maxrl import lag_ops as ops
from maxrl.lag_ops_aws import STATUS_UPLOAD_PROXY, user_data
from maxrl.lag_ops_worker import metadata, payload_hash, write_json


def lanes(slots=4):
    return {
        lane: {
            "slots": slots,
            "hourly_usd": 1.33 if lane.startswith("m") else 1.05,
            "credit_cap_usd": ops.CAPS[lane],
        }
        for lane in ops.LANES
    }


@pytest.mark.parametrize(
    "mode,n,usd", [("late", 270, 333.34), ("standard", 460, 563.92), ("upgrade", 514, 626.78)]
)
def test_frozen_budget(mode, n, usd):
    cfg = lanes()
    jobs = ops.graph(mode, sorting=3 if mode == "late" else 5)
    assert len(set(j.id for j in jobs)) == len(jobs)
    assert sum(j.hours for j in jobs) == n
    assert sum(j.hours * cfg[j.lane]["hourly_usd"] for j in jobs) == pytest.approx(usd)
    assert {"cd-101-C", "cd-101-Old-probes"} == set(next(j.deps for j in jobs if j.id == "cd-101-M-match"))
    if mode == "late":
        assert not any(j.arm in {"M-raw", "Spend-on-training", "Refresh-once", "F160"} for j in jobs)


def test_dependency_reservations_and_time_margin():
    cfg = lanes(1)
    start = ops.NOON
    jobs = ops.graph("tonight", primary=1)
    plan = ops.forecast(jobs, cfg, {}, start)
    t = plan["spans"]
    assert t["smoke"] == (start, start + timedelta(hours=3.6))
    assert t["cd-101-C"][0] >= t["cd-101-Fork"][1]
    assert t["cd-101-S-match"][0] >= max(t["cd-101-C"][1], t["cd-101-Old-probes"][1])
    assert plan["reserved_usd"]["m1"] == pytest.approx(1.2 * 35 * 1.33)
    cfg["m1"]["credit_cap_usd"] = 2
    assert any("insufficient" in x for x in ops.forecast(jobs, cfg, {}, start)["exceptions"])


def test_unverified_slots_do_not_block_an_independent_lane():
    cfg = lanes()
    cfg["a1"]["slots"] = 0
    cfg["m2"]["slots"] = 2
    j = ops.graph("tonight")
    states = {"smoke": {"status": "complete"}}
    plan = ops.forecast(j, cfg, states, ops.NOON - timedelta(hours=12))
    assert plan["spans"]["cd-105-Fork"] == (None, None)
    assert plan["spans"]["cd-103-Fork"][0] is not None
    assert any(ops.readiness(x, states, cfg, ops.NOON - timedelta(hours=12)) for x in j if x.lane == "m2")


def test_tuesday_start_forces_late_ascending_blocks():
    cfg = lanes(100)
    when = ops.NOON + timedelta(days=1)
    mode, jobs, out = ops.choose(cfg, {}, when)
    assert mode == "late"
    assert all(j.seed < 204 for j in jobs if j.task == "sorting" and j.arm != "Calibrate")
    assert out["finish"] <= ops.CUTOFF


@pytest.fixture
def staged_controller(tmp_path, monkeypatch):
    from maxrl import lag_ops_billing

    when = [ops.NOON - timedelta(hours=6)]

    class Clock(ops.datetime):
        @classmethod
        def now(cls, tz=None):
            return when[0].astimezone(tz)

    monkeypatch.setattr(ops, "datetime", Clock)
    monkeypatch.setattr(lag_ops_billing, "refresh", lambda *args: {"accounts": {}})
    submitted = []

    def provider(action, lane, path):
        req = ops.read_json(path)
        if action == "submit":
            submitted.append(req["job"])
        return {"alive": True, "handle": path.stem}

    monkeypatch.setattr(ops, "adapter", provider)
    config = {"lanes": lanes(8), "bindings": {}, "code_sha256": "b" * 64, "base_commit": "a" * 40}
    jobs = ops.graph("upgrade")
    for job in jobs:
        if job.id == "smoke":
            continue
        m = dict(task=job.task, seed=job.seed, arm=job.arm, lr=job.lr, base_commit=config["base_commit"])
        path = tmp_path / "manifests" / (job.id + ".json")
        write_json(path, m)
        config["bindings"][job.id] = {"path": str(path), "sha256": payload_hash(m)}
    states = {
        j.id: {"status": "complete", "lane": j.lane, "attempt": 1}
        for j in jobs if j.arm in {"smoke", "Fork"}
    }
    write_json(tmp_path / "state.json", states)

    def registration(lane, status="verified"):
        write_json(
            tmp_path / "noon" / (lane + ".json"),
            {"status": status, "slots": 0 if status == "unavailable" else 8, "verified_at": when[0].isoformat()},
        )

    return config, when, registration, submitted


def test_staggered_early_admission_then_complete_capacity_freeze(tmp_path, staged_controller):
    cfg, when, register, submitted = staged_controller
    register("m3")
    first = ops.tick(tmp_path, cfg, dispatch=True)
    assert first["mode"] == "preplan" and set(first["awaiting_capacity"]) == {"a2", "a3"}
    assert {"sort-calibrate", "cd-101-C", "cd-104-C", "cd-105-C"} <= set(submitted)
    assert not (tmp_path / "selected.json").exists()
    assert not {"a2", "a3"}.intersection(first["reservations_usd"])
    assert set(submitted) <= {j.id for j in ops.graph("late", sorting=3)}
    when[0] += timedelta(minutes=10)
    register("a2")
    second = ops.tick(tmp_path, cfg, dispatch=True)
    assert second["mode"] == "preplan" and second["awaiting_capacity"] == ["a3"]
    assert {"cd-103-F32", "cd-103-R2"} <= set(submitted)
    assert not {"cd-101-F32", "cd-102-F32"}.intersection(submitted)
    assert second["reservations_usd"]["a2"] == pytest.approx(12 * 1.2 * 1.05)
    early = set(submitted)
    assert all(j.priority < 8 for j in ops.graph("upgrade") if j.id in early)
    when[0] += timedelta(minutes=10)
    ops.tick(tmp_path, cfg, dispatch=True)
    assert len(submitted) == len(early)
    register("a3")
    final = ops.tick(tmp_path, cfg, dispatch=True)
    frozen = ops.read_json(tmp_path / "selected.json")
    assert final["mode"] == frozen["mode"] and final["mode"] in {"standard", "upgrade"}
    assert ops.datetime.fromisoformat(frozen["at"]) < ops.NOON
    assert early <= {row["id"] for row in frozen["jobs"]}
    assert "cd-101-F32" in submitted
    ops.tick(tmp_path, cfg, dispatch=True)
    assert ops.read_json(tmp_path / "selected.json") == frozen
    assert len(submitted) == len(set(submitted))


def test_early_empty_assignment_admits_only_verified_protected_lane_once(tmp_path, staged_controller):
    cfg, when, register, submitted = staged_controller
    for lane in ops.PARTICIPANT_LANES:
        register(lane, "unavailable")
    ops.tick(tmp_path, cfg, dispatch=True)
    frozen = ops.read_json(tmp_path / "selected.json")
    assert frozen["mode"] == "late" and not any(j["lane"] == "m3" for j in frozen["jobs"])
    when[0] = ops.NOON - timedelta(minutes=5)
    register("m3")
    when[0] = ops.NOON + timedelta(minutes=1)  # The hub can poll after verification.
    preview = ops.tick(tmp_path, cfg)
    assert "sort-calibrate" in preview["ready"] and not (tmp_path / "capacity-additions").exists()
    cfg["lanes"]["m3"]["credit_cap_usd"] = 1
    ops.tick(tmp_path, cfg, dispatch=True)
    assert not (tmp_path / "capacity-additions").exists()
    cfg["lanes"]["m3"]["credit_cap_usd"] = 300
    ops.tick(tmp_path, cfg, dispatch=True)
    assert "sort-calibrate" in submitted and ops.read_json(tmp_path / "selected.json") == frozen
    combined = ops.effective_selection(tmp_path, frozen)["jobs"]
    assert combined[:len(frozen["jobs"])] == frozen["jobs"]
    extra = combined[len(frozen["jobs"]):]
    assert len(extra) == 28 and all(j["lane"] == "m3" and j["priority"] < 8 for j in extra)
    assert {j["seed"] for j in extra if j["id"].startswith("sort-20")} == {201, 202, 203}
    addition = tmp_path / "capacity-additions/m3.json"
    original = addition.read_bytes()
    when[0] += timedelta(minutes=1)
    register("a2")  # First verified after noon, even though its assignment was empty.
    register("m3", "unavailable")
    ops.tick(tmp_path, cfg, dispatch=True)
    assert not (tmp_path / "capacity-additions/a2.json").exists()
    assert addition.read_bytes() == original and submitted.count("sort-calibrate") == 1
    different = {**frozen, "at": when[0].isoformat()}
    with pytest.raises(ValueError, match="conflicts with original"):
        ops.effective_selection(tmp_path, different)


def test_exact_noon_freezes_without_missing_lane_and_keeps_existing_work(tmp_path, staged_controller):
    cfg, when, register, submitted = staged_controller
    register("a2")
    when[0] = ops.NOON - timedelta(seconds=1)
    pre = ops.tick(tmp_path, cfg, dispatch=True)
    assert pre["mode"] == "preplan" and "cd-103-F32" in submitted
    assert "cd-101-F32" not in submitted and "sort-calibrate" not in submitted
    assert all("missed noon" not in issue for issue in pre["exceptions"])
    early = set(submitted)
    # A lost lane still has earlier running and completed work to account for.
    states = ops.read_json(tmp_path / "state.json")
    states["cd-103-R2"].update(status="complete", accounted_usd=0.25)
    write_json(tmp_path / "state.json", states)
    register("a2", "unavailable")
    register("a3", "unavailable")
    when[0] = ops.NOON
    final = ops.tick(tmp_path, cfg, dispatch=True)
    frozen = ops.read_json(tmp_path / "selected.json")
    selected = {r["id"] for r in frozen["jobs"]}
    assert frozen["mode"] == final["mode"] == "late"
    assert ops.datetime.fromisoformat(frozen["at"]) == ops.NOON
    assert early | {"smoke", "cd-105-Fork", "cd-104-M-match", "cd-105-S-match"} <= selected
    assert not any(j.priority >= 8 or j.lane in {"a3", "m3"} for j in ops.graph("upgrade") if j.id in selected)
    assert final["reservations_usd"]["a2"] > 0 and "a3" not in final["reservations_usd"]
    assert final["jobs"]["cd-103-R2"]["accounted_usd"] == 0.25
    assert any("m3: missed noon start" in w and "no verified slots" in w for w in final["exceptions"])
    assert any("a3: missed noon start" in w and "unavailable" in w for w in final["exceptions"])
    when[0] += timedelta(minutes=10)
    register("a3")
    replay = ops.tick(tmp_path, cfg, dispatch=True)
    assert any("a3: missed noon start" in w and "after" in w for w in replay["exceptions"])
    assert ops.read_json(tmp_path / "selected.json") == frozen
    assert len(submitted) == len(set(submitted)) and "cd-101-F32" not in submitted


def test_aws_backfill_keeps_bindings_and_reserves_the_original_queue(tmp_path, staged_controller):
    from dataclasses import asdict, replace

    cfg, when, register, submitted = staged_controller
    canonical = {j.id: j for j in ops.graph("late")}
    older = ["smoke", "cd-103-Fork", "cd-105-Fork", "cd-105-C"]
    frozen = {"mode": "late", "at": when[0].isoformat(), "jobs": [asdict(canonical[i]) for i in older]}
    write_json(tmp_path / "selected.json", frozen)
    backfill = {"selection_sha256": payload_hash(frozen), "from_lane": "a2", "to_lane": "a1",
                "jobs": list(ops.AWS_BACKFILL_JOBS)}
    write_json(tmp_path / "aws-backfill.json", backfill)
    cfg["lanes"]["a1"]["slots"] = 2
    when[0] += timedelta(minutes=5)
    register("a2")
    fork = "cd-103-Fork"
    first, second = ops.AWS_BACKFILL_JOBS
    rows = ops.effective_selection(tmp_path, ops.read_json(tmp_path / "selected.json"))["jobs"]
    assert [r["id"] for r in rows] == [*older, first, second]
    for job in (first, second):
        actual = next(r for r in rows if r["id"] == job)
        assert payload_hash(actual) == payload_hash(asdict(replace(canonical[job], lane="a1")))
        old_gift = tmp_path / "ready/a2" / (job + ".json")
        gift = tmp_path / "ready/a1" / (job + ".json")
        cfg["bindings"][job]["requires_transfer"] = [str(old_gift)]
        write_json(old_gift, {})
        assert ops.lookup_manifest(cfg, ops.Job(**actual)) is None
        write_json(gift, {})
        assert payload_hash(ops.lookup_manifest(cfg, ops.Job(**actual))["manifest"]) == cfg["bindings"][job]["sha256"]
    # Spare capacity cannot jump an original job whose input is still transferring.
    missing = tmp_path / "ready/a1/cd-105-C.json"
    cfg["bindings"]["cd-105-C"]["requires_transfer"] = [str(missing)]
    ops.tick(tmp_path, cfg, dispatch=True)
    assert submitted == []
    assert not (tmp_path / "capacity-additions/a2.json").exists()
    write_json(missing, {})
    ops.tick(tmp_path, cfg, dispatch=True)
    assert submitted == ["cd-105-C", first]
    assert ops.read_json(tmp_path / "state.json")[first]["lane"] == "a1"
    # Never consume carried-over budget reserved for earlier work.
    jobs = [ops.Job(**r) for r in rows]
    states = {j: {"status": "complete"} for j in ("smoke", fork, "cd-105-Fork")}
    cfg["lanes"]["a1"]["credit_cap_usd"] = 8
    schedule = ops.forecast(jobs, cfg["lanes"], states, when[0])
    assert schedule["spans"]["cd-105-C"][0] == when[0]
    assert schedule["spans"][first] == schedule["spans"][second] == (None, None)
    assert not any(issue.startswith("a1: insufficient") for issue in schedule["exceptions"])
    # With one original waiting on a transfer from another lane, forecast reserves
    # its place even when a ready backfill could occupy an idle slot.
    cfg["lanes"]["a1"]["credit_cap_usd"] = ops.CAPS["a1"]
    states.pop("cd-105-Fork")
    schedule = ops.forecast(jobs, cfg["lanes"], states, when[0])
    assert schedule["spans"][first][0] >= schedule["spans"]["cd-105-C"][0] > when[0]
    with pytest.raises(ValueError, match="already assigned"):
        ops.select_queue(tmp_path, cfg["lanes"], {first: {"lane": "a2"}}, when[0])
    write_json(tmp_path / "aws-backfill.json", {**backfill, "jobs": [first, "cd-103-F160"]})
    with pytest.raises(ValueError, match="conflicts"):
        ops.effective_selection(tmp_path, frozen)


def test_unavailable_earlier_seed_cannot_displace_other_protected_work():
    cfg = lanes(8)
    cfg["a3"]["slots"] = 0
    # Only one of the two a1 efficiency pairs fits alongside seed 105's primary block.
    cfg["a1"]["credit_cap_usd"] = (32 + 12) * 1.05 * 1.2
    jobs, forecast = ops.protected_queue(cfg, {"smoke": {"status": "complete"}}, ops.NOON)
    selected = {j.id for j in jobs}
    assert {"cd-105-C", "cd-105-M-match", "cd-105-S-match", "cd-104-F32", "cd-104-R2"} <= selected
    assert not {"cd-105-F32", "cd-105-R2", "cd-101-F32"}.intersection(selected)
    assert {"cd-103-F32", "cd-103-R2"} <= selected
    assert forecast["reserved_usd"]["a1"] == pytest.approx(cfg["a1"]["credit_cap_usd"])
    assert not forecast["exceptions"]


def test_noon_start_uses_native_worker_evidence_including_finished_retries(tmp_path):
    before = (ops.NOON - timedelta(minutes=12)).isoformat()
    after = (ops.NOON + timedelta(minutes=2)).isoformat()
    cfg = lanes()
    for lane in ops.PARTICIPANT_LANES:
        write_json(tmp_path / "noon" / (lane + ".json"), {"status": "verified", "verified_at": before})
    states = {
        "sort-calibrate": {"lane": "m3", "status": "submitted", "handle": "exchange/sort-calibrate/1", "started_at": before},
        "cd-103-F32": {"lane": "a2", "status": "complete", "attempts": [{"started_at": before}]},
        "cd-101-F32": {"lane": "a3", "status": "running", "handle": "i-001", "started_at": before, "heartbeat": {"started_at": after}},
    }
    issues = ops.noon_exceptions(tmp_path, cfg, states, ops.NOON + timedelta(minutes=3))
    assert issues == [
        "m3: missed noon start; verified capacity has no confirmed worker start by the deadline",
        "a3: missed noon start; first confirmed worker start was after the deadline",
    ]


def test_read_only_plan_matches_preplan_and_frozen_selection(tmp_path, staged_controller, monkeypatch, capsys):
    import json
    import sys

    cfg, when, register, _ = staged_controller
    register("a2")
    cfg["lanes"]["a2"].update(provider="exchange", slots=0)
    write_json(tmp_path / "config.json", cfg)
    monkeypatch.setattr(sys, "argv", ["maxrl.lag_ops", "plan", "--root", str(tmp_path)])
    ops.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "preplan" and plan["awaiting_capacity"] == ["m3", "a3"]
    assert "cd-103-F32" in {j["id"] for j in plan["jobs"]}
    assert not (tmp_path / "selected.json").exists() and not (tmp_path / "requests").exists()
    when[0] += timedelta(minutes=35)
    ops.main()
    stale = json.loads(capsys.readouterr().out)
    assert "a2" in stale["awaiting_capacity"] and "cd-103-F32" not in {j["id"] for j in stale["jobs"]}
    frozen = {"mode": "late", "jobs": [plan["jobs"][0]], "at": ops.NOON.isoformat()}
    write_json(tmp_path / "selected.json", frozen)
    ops.main()
    preview = json.loads(capsys.readouterr().out)
    assert preview["mode"] == "late" and preview["jobs"] == frozen["jobs"]


def test_preplan_hub_never_releases_second_attempt_for_recipient(tmp_path, staged_controller, monkeypatch):
    from scripts import lag_portable_control

    cfg, _, register, submitted = staged_controller
    cfg["lanes"]["a2"]["provider"] = "exchange"
    register("a2")
    monkeypatch.setattr(lag_portable_control, "sync_hub", lambda *args: [])
    states = ops.read_json(tmp_path / "state.json")
    states["cd-103-F32"] = {
        "status": "pending", "lane": "a2", "attempt": 2, "attempts": [{"status": "infra_failure"}]
    }
    write_json(tmp_path / "state.json", states)
    view = ops.tick(tmp_path, cfg, dispatch=True)
    assert view["mode"] == "preplan" and "cd-103-R2" in submitted
    assert "cd-103-F32" not in submitted and not (tmp_path / "requests/cd-103-F32.2.json").exists()


def test_observed_forecast_replaces_estimates_after_two_steps_and_eval():
    cfg = lanes()
    hb = {
        "recent_steps": [
            {"step": i, "generation_seconds": 300, "backward_seconds": 19, "checkpoint_seconds": 5}
            for i in (1, 2)
        ],
        "stage_timings": {"validation_seconds": 1260},
    }
    states = {"cd-101-C": {"lane": "m1", "heartbeat": hb}}
    cfg = ops.apply_observations(cfg, states)
    p = cfg["m1"]["profiles"]["countdown/C/main"]
    assert p["worker_hours"] == pytest.approx((32 * 324 + 8 * 1260) / 3600)
    assert p["representative_updates"] == 2 and p["evaluations"] == 1


def test_bindings_enforce_identity_and_transfer(tmp_path):
    job = next(j for j in ops.graph("tonight") if j.arm == "C")
    m = {"seed": 101, "task": "countdown", "arm": "C", "base_commit": "a" * 40, "inputs": {}}
    f = tmp_path / "manifest.json"
    write_json(f, m)
    receipt = tmp_path / "ready"
    cfg = {
        "base_commit": m["base_commit"],
        "bindings": {
            job.id: {"path": str(f), "sha256": payload_hash(m), "requires_transfer": [str(receipt)]}
        },
    }
    assert ops.lookup_manifest(cfg, job) is None
    receipt.touch()
    assert ops.lookup_manifest(cfg, job) == {"manifest": m}
    m["seed"] = 102
    write_json(f, m)
    with pytest.raises(ValueError, match="digest"):
        ops.lookup_manifest(cfg, job)


def test_status_has_no_sealed_data(tmp_path):
    write_json(tmp_path / "heartbeat.json", {"stage": "backward", "loss": 1.7, "sealed_test_pass1": 0.75})
    write_json(tmp_path / "sealed/test.json", {"secret": 42})
    info = metadata(tmp_path)
    assert "sealed" not in str(info) and "secret" not in str(info) and info["loss"] == 1.7
    write_json(tmp_path / "steps/000001/metrics.json", {"step": 1, "generation_seconds": 300, "pass1": 0.5})
    assert metadata(tmp_path)["recent_steps"] == [{"step": 1, "generation_seconds": 300}]


def test_infra_retry_once_with_checkpoint_only(tmp_path, monkeypatch):
    lane = lanes()["m1"]
    key = "cd-101-C"
    state = {key: {"attempt": 1, "status": "running", "lane": "m1"}}
    monkeypatch.setattr(
        ops,
        "adapter",
        lambda *a: {"alive": False, "infrastructure_failure": True, "verified_checkpoint": "f" * 64},
    )
    ops.reconcile(tmp_path, state, {"lanes": {"m1": lane}})
    assert state[key]["attempt"] == 2 and state[key]["status"] == "pending"
    state[key]["status"] = "running"
    ops.reconcile(tmp_path, state, {"lanes": {"m1": lane}})
    assert state[key]["attempt"] == 2 and state[key]["status"] == "infra_failure"


def test_aws_bootstrap_hard_stop_and_digest():
    req = {"job": "cd-101-C", "attempt": 1, "timeout_seconds": 60}
    cfg = dict(
        root="/countdown/lag-window-v1",
        repo="/opt/lag",
        lane="a1",
        s3_workspace="s3://fixture/prefix",
        source_sha256="a" * 64,
    )
    script = user_data(cfg, req)
    assert "sha256sum -c -" in script and "uv sync --frozen" in script and "shutdown -h" in script
    assert STATUS_UPLOAD_PROXY in script and 'PATH="$work/bin:$PATH" ' in script
    assert "export LAG_STATUS_JSON=/countdown/lag-window-v1/control/cd-101-C/1/status.json" in script


def test_aws_upload_pins_each_heartbeat_and_preserves_other_transfers(tmp_path):
    import os
    import subprocess

    source = tmp_path / "worker control" / "status.json"
    source.parent.mkdir()
    source.write_text("first")
    shim = tmp_path / "aws"
    shim.write_text(STATUS_UPLOAD_PROXY)
    shim.chmod(0o700)
    aws = tmp_path / "real aws"
    aws.write_text(
        '#!/bin/bash\nset -eu\n'
        'if [[ "$3" == "$LAG_STATUS_JSON" ]]; then exit 99; fi\n'
        'printf second > "$LAG_STATUS_JSON.new"\nmv "$LAG_STATUS_JSON.new" "$LAG_STATUS_JSON"\n'
        'printf "%s\\n" "$1" "$2" "$4" "$5"\ncat "$3"\nexit "${AWS_TEST_EXIT:-0}"\n'
    )
    aws.chmod(0o700)
    env = {**os.environ, "TMPDIR": str(tmp_path), "LAG_AWS_CLI": str(aws), "LAG_STATUS_JSON": str(source)}
    target = "s3://bucket/control/a/1/status.json"
    argv = [str(shim), "s3", "cp", str(source), target, "--only-show-errors"]
    files_before = set(tmp_path.iterdir())
    for expected in ("first", "second"):
        result = subprocess.run(argv, env=env, capture_output=True, text=True, check=True)
        assert result.stdout.splitlines() == ["s3", "cp", target, "--only-show-errors", expected]
    assert subprocess.run(argv, env={**env, "AWS_TEST_EXIT": "23"}, capture_output=True).returncode == 23
    assert set(tmp_path.iterdir()) == files_before
    aws.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    for args in (["s3", "sync", "checkpoints", target], ["s3", "cp", target, str(source)]):
        assert subprocess.check_output([str(shim), *args], env=env, text=True).splitlines() == args


@pytest.mark.parametrize(
    "instance_state,run_error,expected",
    [
        ("stopping", None, "preflight"),
        ("shutting-down", None, "preflight"),
        ("stopped", None, "launched"),
        ("stopped", "VcpuLimitExceeded", "deferred"),
        ("stopped", "InsufficientInstanceCapacity", "deferred"),
        ("stopped", "Client.VcpuLimitExceeded", "deferred"),
        ("stopped", "Server.InsufficientInstanceCapacity", "deferred"),
        ("stopped", "InternalError", "unknown"),
    ],
)
def test_ec2_quota_defers_only_confirmed_rejections(monkeypatch, instance_state, run_error, expected):
    import json
    import subprocess
    from maxrl import lag_ops_aws as cloud

    run_calls = []

    def cli(cmd, **kwargs):
        operations = {"describe-instances", "get-service-quota", "describe-instance-types", "run-instances"}
        operation = next(x for x in cmd if x in operations)
        if operation == "get-service-quota":
            data = {"Quota": {"Value": 4}}
        elif operation == "describe-instances":
            name, values = cmd[-1].split(",Values=")
            present = name == "Name=instance-state-name" and instance_state in values.split(",")
            rows = [{"InstanceId": "i-old", "InstanceType": "g5.xlarge", "State": {"Name": instance_state}}]
            data = {"Reservations": [{"Instances": rows}] if present else []}
        elif operation == "describe-instance-types":
            data = {"InstanceTypes": [{"InstanceType": "g5.xlarge", "VCpuInfo": {"DefaultVCpus": 4}}]}
        else:
            run_calls.append(cmd)
            if run_error is not None:
                # An unrelated error can mention the quota in its free-text message.
                diagnostic = f"An error occurred ({run_error}) when calling the RunInstances operation: "
                diagnostic += "VcpuLimitExceeded"
                raise subprocess.CalledProcessError(254, cmd, stderr=diagnostic)
            data = {"Instances": [{"InstanceId": "i-new"}]}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(data), stderr="")

    monkeypatch.setattr(cloud.subprocess, "run", cli)
    monkeypatch.setattr(cloud, "spec", lambda cfg: {"LaunchTemplateId": "lt-example", "Version": "1"})
    monkeypatch.setattr(cloud, "user_data", lambda cfg, request: "fixture")
    cfg = {"profile": "fixture", "region": "us-east-2"}
    req = {"job": "cd-104-F32", "attempt": 2}
    if expected == "unknown":
        with pytest.raises(subprocess.CalledProcessError):
            cloud.submit(cfg, req)
    elif expected == "launched":
        assert cloud.submit(cfg, req) == {"handle": "i-new"}
    else:
        reason = run_error.split(".")[-1] if run_error else "VcpuLimitExceeded"
        assert cloud.submit(cfg, req) == {"deferred": reason}
    assert len(run_calls) == (0 if expected == "preflight" else 1)
    if run_calls:
        cmd = run_calls[0]
        assert cmd[cmd.index("--client-token") + 1] == payload_hash(req)


@pytest.mark.parametrize("ambiguous", [False, True])
def test_quota_deferral_preserves_retry_and_releases_only_confirmed_reservation(
    tmp_path, monkeypatch, ambiguous
):
    import subprocess

    job = next(j for j in ops.graph("standard") if j.id == "cd-104-F32")
    cfg = {"code_sha256": "a" * 64, "lanes": {job.lane: {"provider": "aws", "hourly_usd": 1.05}}}
    history = {"attempt": 1, "estimated_usd": 1.23, "status": "infra_failure"}
    state = {
        job.id: {
            "lane": job.lane,
            "status": "pending",
            "attempt": 2,
            "attempts": [history],
            "accounted_usd": 1.23,
            "resume_checkpoint_sha256": "b" * 64,
        }
    }

    def submit(action, lane, request_path):
        assert action == "submit" and ops.read_json(request_path)["attempt"] == 2
        if ambiguous:
            raise subprocess.TimeoutExpired("aws", 90)
        return {"deferred": "VcpuLimitExceeded"}

    monkeypatch.setattr(ops, "adapter", submit)
    assert not ops.reserve_and_submit(tmp_path, cfg, state, job, ops.NOON, 1, {})
    saved = ops.read_json(tmp_path / "state.json")[job.id]
    assert saved["attempt"] == 2 and saved["attempts"] == [history] and saved["accounted_usd"] == 1.23
    assert saved["resume_checkpoint_sha256"] == "b" * 64 and not saved.get("handle")
    if ambiguous:
        assert saved["status"] == "submitting" and saved["control_error"]
        assert saved["started_at"] and saved["reserved_until"] and not saved.get("quota_retry_at")
    else:
        assert saved["status"] == "pending" and not saved.get("control_error")
        assert not saved.get("started_at") and not saved.get("reserved_until")
        assert ops.datetime.fromisoformat(saved["quota_retry_at"]) > ops.NOON


def test_ec2_quota_backoff_applies_to_lane_until_new_headroom(tmp_path, staged_controller, monkeypatch):
    cfg, when, _, _ = staged_controller
    cfg["lanes"]["a1"]["provider"] = "aws"
    normal = ops.adapter
    rejected = []

    def submit(action, lane, path):
        if action == "submit" and lane.get("provider") == "aws":
            rejected.append(ops.read_json(path)["job"])
            return {"deferred": "VcpuLimitExceeded"}
        return normal(action, lane, path)

    monkeypatch.setattr(ops, "adapter", submit)
    summary = ops.tick(tmp_path, cfg, dispatch=True)
    assert len(rejected) == 1
    key = rejected[0]
    saved = ops.read_json(tmp_path / "state.json")
    assert summary["jobs"][key]["deferral_reason"] == "VcpuLimitExceeded"
    assert summary["jobs"][key]["quota_retry_at"] == saved[key]["quota_retry_at"]
    assert saved[key]["status"] == "pending" and saved[key]["attempt"] == 1
    assert any(s["status"] == "submitted" and s["lane"] == "m1" for s in saved.values())
    retry_at = ops.datetime.fromisoformat(saved[key]["quota_retry_at"])
    when[0] = retry_at - timedelta(seconds=1)
    ops.tick(tmp_path, cfg, dispatch=True)
    assert rejected == [key]
    when[0] = retry_at + timedelta(seconds=1)
    monkeypatch.setattr(ops, "adapter", normal)
    ops.tick(tmp_path, cfg, dispatch=True)
    latest = ops.read_json(tmp_path / "state.json")[key]
    assert latest["status"] == "submitted" and latest["attempt"] == 1 and latest["handle"]


def test_quota_retry_replays_original_token_only_if_original_reservation_fits(tmp_path, monkeypatch):
    job = next(j for j in ops.graph("standard") if j.id == "cd-104-F32")
    cfg = {"code_sha256": "a" * 64, "lanes": {job.lane: {"provider": "aws", "hourly_usd": 1.05}}}
    seen = []

    def submit(action, lane, path):
        assert action == "submit"
        seen.append(ops.read_json(path))
        return {"deferred": "InsufficientInstanceCapacity"} if len(seen) == 1 else {"handle": "i-resumed"}

    monkeypatch.setattr(ops, "adapter", submit)
    states = {}
    assert not ops.reserve_and_submit(tmp_path, cfg, states, job, ops.NOON, 2, {})
    retry_at = ops.datetime.fromisoformat(states[job.id]["quota_retry_at"]) + timedelta(seconds=1)
    assert not ops.reserve_and_submit(tmp_path, cfg, states, job, retry_at, 1, {})
    assert len(seen) == 1
    assert ops.reserve_and_submit(tmp_path, cfg, states, job, retry_at, 3, {})
    assert len(seen) == 2 and seen[0] == seen[1]
    assert ops.datetime.fromisoformat(states[job.id]["reserved_until"]) == retry_at + timedelta(hours=2)


def test_early_release_keeps_gpu_active_but_unlocks_dependency():
    jobs = ops.graph("tonight", primary=1)
    states = {key: {"status": "complete"} for key in ("smoke", "cd-101-Old-probes", "cd-101-Fork")}
    states["cd-101-C"] = {
        "status": "running",
        "heartbeat": {"schedule_ready": True},
        "reserved_until": (ops.NOON + timedelta(hours=3)).isoformat(),
    }
    m = next(j for j in jobs if j.arm == "M-match")
    assert ops.readiness(m, states, lanes(), ops.NOON)
    out = ops.forecast(jobs, lanes(), states, ops.NOON)
    assert out["spans"][m.id][0] == ops.NOON
    assert out["spans"]["cd-101-C"][1] > ops.NOON


def test_timer_dispatches_before_background_relay(monkeypatch, tmp_path):
    from scripts import lag_ops_timer as timer

    events = []
    write_json(tmp_path / "config.json", {"relay": True})

    def tick(root, config, dispatch):
        events.append("tick")
        return {"terminal": False, "exceptions": []}

    monkeypatch.setattr(timer, "tick", tick)
    monkeypatch.setattr(timer, "register", lambda root, action: "gui/test/relay")
    monkeypatch.setattr(timer.subprocess, "run", lambda argv, **kw: events.append(argv))
    timer.supervise(tmp_path)
    assert events == ["tick", ["launchctl", "kickstart", "gui/test/relay"]]


@pytest.mark.parametrize("monitor_profile", [None, "monitor"])
def test_aws_status_routes_operational_reads_and_recovery(monkeypatch, monitor_profile):
    from pathlib import Path
    from maxrl import lag_ops_aws as cloud

    cfg = {"profile": "owner", "s3_workspace": "s3://study/prefix"}
    if monitor_profile:
        cfg["monitor_profile"] = monitor_profile
    calls = []

    def aws(reader, service, operation, *args):
        profile = reader["profile"]
        if service == "ec2":
            assert operation == "describe-instances" and profile == (monitor_profile or "owner")
            return {"Reservations": [{"Instances": [{
                "InstanceId": "i-1", "State": {"Name": "terminated"},
                "StateReason": {"Code": "Server.InternalError"},
            }]}]}
        assert service == "s3api"
        flag = "--prefix" if operation == "list-objects-v2" else "--key"
        key = args[args.index(flag) + 1]
        calls.append((operation, key))
        assert profile == ((monitor_profile or "owner") if "/control/" in key else "owner")
        if operation == "list-objects-v2":
            return {"Contents": [] if key.endswith("/receipt.json") else [{"Key": key}]}
        assert operation == "get-object"
        Path(args[-1]).write_text("{}")
        return {}

    def recovery(reader, request, bucket, prefix, get):
        assert reader["profile"] == "owner"
        assert get("jobs/cd-101-C/resume.json") == {}
        return "verified"

    monkeypatch.setattr(cloud, "aws", aws)
    monkeypatch.setattr(cloud, "verify_recovery", recovery)
    result = cloud.status(cfg, {"job": "cd-101-C", "attempt": 1})
    assert result == {"handle": "i-1", "alive": False, "started": {}, "status": {},
                      "infrastructure_failure": True, "verified_checkpoint": "verified"}
    assert ("get-object", "prefix/jobs/cd-101-C/resume.json") in calls
    assert cfg["profile"] == "owner"


def test_aws_status_propagates_monitor_permission_errors(monkeypatch):
    import subprocess
    from maxrl import lag_ops_aws as cloud

    calls = []

    def denied(reader, *args):
        calls.append(reader["profile"])
        raise subprocess.CalledProcessError(1, args, stderr="AccessDenied")

    monkeypatch.setattr(cloud, "aws", denied)
    with pytest.raises(subprocess.CalledProcessError):
        cloud.status({"profile": "owner", "monitor_profile": "monitor"}, {"job": "cd-101-C", "attempt": 1})
    assert calls == ["monitor"]


def test_aws_recovery_checks_bound_manifest_and_full_object_checksums(monkeypatch):
    import base64
    from maxrl import lag_ops_aws as cloud
    from maxrl.lag_engine import RunManifest
    from dataclasses import asdict

    sha = "a" * 64
    m = RunManifest(
        "countdown",
        "C",
        101,
        "0" * 40,
        {"parent": "/countdown/lag-window-v1/jobs/cd-101-Fork/parent/checkpoint"},
    )
    prefix = "jobs/cd-101-C"
    hashes = {"model.safetensors": sha}
    records = {
        f"{prefix}/resume.json": dict(
            step=2, slot=0, manifest_key=m.key, checkpoint_id="fixture/2", hashes=hashes
        ),
        f"{prefix}/steps/000002/metrics.json": dict(checkpoint_id="fixture/2"),
        f"{prefix}/steps/000002/checkpoint-sha256.json": hashes,
    }
    calls = []

    def head(cfg, *args):
        calls.append(args)
        return {"ChecksumSHA256": base64.b64encode(bytes.fromhex(sha)).decode()}

    monkeypatch.setattr(cloud, "aws", head)
    req = {"job": "cd-101-C", "manifest": asdict(m)}
    cfg = {"root": "/countdown/lag-window-v1"}
    expected = {f"{prefix}/resume-slots/0/model.safetensors": sha}
    assert cloud.verify_recovery(cfg, req, "study", "prefix", records.get) == payload_hash(expected)
    assert "head-object" in calls[0]
    records[f"{prefix}/resume.json"]["manifest_key"] = "wrong"
    with pytest.raises(ValueError, match="Unrelated"):
        cloud.verify_recovery(cfg, req, "study", "prefix", records.get)


def test_old_probe_interval_persists_across_sparse_reconcile_polls(tmp_path, monkeypatch):
    key = "cd-101-Old-probes"
    start = ops.NOON

    def heartbeat(step, seconds, stage="sampling-old-probes"):
        return {
            "attempt": 1,
            "step": step,
            "stage": stage,
            "progress_at": (start + timedelta(seconds=seconds)).isoformat(),
            "estimated_usd": 0.1,
            "at": (start + timedelta(hours=2)).isoformat(),
        }

    cfg = {"lanes": {"m1": lanes()["m1"]}}
    states = {
        key: {
            "attempt": 1,
            "status": "running",
            "started_at": start.isoformat(),
            "lane": "m1",
            "heartbeat": heartbeat(1, 0),
        }
    }

    def poll(states, event):
        monkeypatch.setattr(ops, "adapter", lambda *a: {"handle": "fixture", "status": event})
        ops.reconcile(tmp_path, states, cfg)
        return ops.read_json(tmp_path / "state.json")

    # First interval is recoverable from the legacy state of an already running job.
    states = poll(states, heartbeat(1, 650, "old-probe-bank-ready"))
    assert states[key]["old_probe_progress"]["seconds_per_shard"] == 650
    # The end of shard one and the start of shard two are one boundary.
    states = poll(states, heartbeat(2, 651))
    states = poll(states, heartbeat(2, 651))
    assert ops.alerts(states, {}, start + timedelta(seconds=650 + 1950)) == []
    assert any("32.5 minutes" in s for s in ops.alerts(states, {}, start + timedelta(seconds=650 + 1951)))
    # Three skipped boundaries at an average of 500s each cannot reduce the threshold.
    states = poll(states, heartbeat(5, 2150))
    saved = states[key]["old_probe_progress"].copy()
    assert saved["completed"] == 4 and saved["seconds_per_shard"] == 650
    states = poll(states, heartbeat(3, 1400))
    assert states[key]["old_probe_progress"] == saved
    # A later, slower span raises the per-shard estimate (1500s for two shards).
    states = poll(states, heartbeat(7, 3650))
    assert states[key]["old_probe_progress"]["seconds_per_shard"] == 750


def test_old_probe_floor_and_retry_attempt_are_independent():
    key = "cd-104-Old-probes"
    start = ops.NOON
    state = {
        "attempt": 2,
        "status": "running",
        "started_at": start.isoformat(),
        "old_probe_progress": {
            "attempt": 1,
            "completed": 12,
            "progress_at": start.isoformat(),
            "seconds_per_shard": 990,
        },
    }

    def observe(attempt, step, seconds):
        ops.observe_old_probe_progress(
            state,
            {
                "stage": "sampling-old-probes",
                "step": step,
                "attempt": attempt,
                "progress_at": (start + timedelta(seconds=seconds)).isoformat(),
            },
        )

    observe(2, 1, 0)
    assert state["old_probe_progress"]["seconds_per_shard"] is None
    observe(1, 15, 800)
    assert state["old_probe_progress"]["completed"] == 0
    observe(2, 2, 120)
    assert state["old_probe_progress"]["seconds_per_shard"] == 120
    assert ops.alerts({key: state}, {}, start + timedelta(seconds=120 + 1800)) == []
    assert any("30 minutes" in s for s in ops.alerts({key: state}, {}, start + timedelta(seconds=120 + 1801)))
