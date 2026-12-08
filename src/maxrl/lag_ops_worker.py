"""Execute a frozen job on one GPU. Only operational metadata leaves the worker."""

import argparse
import base64
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path


def utc():
    return datetime.now(UTC).isoformat()


def payload_hash(record):
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".write-", mode="w", delete=False) as handle:
        try:
            json.dump(value, handle, sort_keys=True, allow_nan=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(handle.name, path)
        finally:
            Path(handle.name).unlink(missing_ok=True)


def code_hash(repo):
    repo = Path(repo)
    h = hashlib.sha256()
    for path in sorted(
        [
            *repo.glob("src/maxrl/*.py"),
            *repo.glob("scripts/*.py"),
            *repo.glob("configs/*.json"),
            repo / "pyproject.toml",
            repo / "uv.lock",
        ]
    ):
        h.update(path.relative_to(repo).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def validate_request(request):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", request["job"]) or request["attempt"] not in (1, 2):
        raise ValueError("Invalid job identity")
    if not re.fullmatch(r"[a-f0-9]{64}", request["code_sha256"]):
        raise ValueError("Expected integration source digest")
    if not math.isfinite(request["hourly_usd"]) or request["hourly_usd"] <= 0:
        raise ValueError("Invalid hourly cost")
    if not 1 <= request["timeout_seconds"] <= 86400:
        raise ValueError("Worker time limit must be between one second and 24 hours")
    cutoff = datetime.fromisoformat(request["finish_by"])
    if cutoff.tzinfo is None:
        raise ValueError("Expected timezone-aware cutoff")
    return cutoff


def worker_command(request, root, directory):
    job = request["job"]
    manifest = request.get("manifest")
    if job == "smoke":
        result = [sys.executable, "-m", "maxrl.lag_engine_smoke", "--out", str(directory), "--device", "cuda"]
        for key in ("checkpoint", "rows"):
            if request.get(key):
                result.extend(["--" + key, request[key]])
        return result
    if manifest is None:
        raise ValueError(f"Missing frozen manifest for {job}")
    path = root / "manifests" / (job + ".json")
    if path.exists() and payload_hash(json.loads(path.read_text())) != payload_hash(manifest):
        raise ValueError(f"Frozen manifest changed for {job}")
    if not path.exists():
        write_json(path, manifest)
    return [
        sys.executable,
        "-m",
        "maxrl.lag_runtime",
        "--manifest",
        str(path),
        "--out",
        str(directory),
        "--device",
        "cuda",
        "--hourly-usd",
        str(request["hourly_usd"]),
    ]


def metadata(directory):
    """Allowlist progress fields. Never open evaluation files or return their contents."""
    info = {}
    hb = directory / "heartbeat.json"
    if hb.is_file():
        event = json.loads(hb.read_text())
        for key in (
            "step",
            "stage",
            "checkpoint",
            "elapsed_seconds",
            "responses",
            "tokens",
            "gradient_norm",
            "loss",
            "peak_gpu_memory",
            "peak_gpu_memory_bytes",
            "stage_seconds",
            "stage_timings",
            "checkpoint_sha256",
            "generated_tokens",
            "generated_responses",
            "global_step",
            "next_step",
            "failure_type",
            "estimated_spend",
            "validation_artifact",
            "estimated_remaining_seconds",
        ):
            if key in event:
                info[key] = event[key]
        info["progress_at"] = datetime.fromtimestamp(hb.stat().st_mtime, UTC).isoformat()
    # The two most recent immutable step summaries provide representative timings
    # even when a ten-minute controller tick skips over several updates.
    timings = []
    for path in sorted((directory / "steps").glob("*/metrics.json"))[-2:]:
        record = json.loads(path.read_text())
        timings.append(
            {
                k: record[k]
                for k in ("step", "generation_seconds", "backward_seconds", "checkpoint_seconds")
                if k in record
            }
        )
    info["recent_steps"] = timings
    info["schedule_ready"] = (directory / "schedule-ready.json").is_file()
    info["continuation_ready"] = (directory / "continuation-ready.json").is_file()
    stage = info.get("stage", "")
    timing = info.get("stage_timings", {})
    stage_timer = {
        "preparing-batch": "generation_seconds",
        "backward": "backward_seconds",
        "checkpointing": "checkpoint_seconds",
        "evaluating-validation": "validation_seconds",
        "evaluating-test": "test_seconds",
    }.get(stage)
    if stage_timer and stage_timer in timing:
        info["stage_seconds"] = timing[stage_timer]
    elif stage == "evaluating-test" and timing.get("validation_seconds"):
        info["stage_seconds"] = 4 * timing["validation_seconds"]
    info["validation_artifacts"] = len(list((directory / "validation").glob("*.json")))
    return info


def run(request, root, repo, commit=lambda: None):
    cutoff = validate_request(request)
    if code_hash(repo) != request["code_sha256"]:
        raise ValueError("Worker integration source hash mismatch")
    root = Path(root)
    key = request["job"]
    directory = root / "jobs" / key
    ctl = root / "control" / key / str(request["attempt"])
    ctl.mkdir(parents=True, exist_ok=True)
    receipt = ctl / "receipt.json"
    if receipt.is_file():
        result = json.loads(receipt.read_text())
        if result["request_sha256"] != payload_hash(request):
            raise ValueError("Worker receipt does not match the request")
        return result
    transfer_seconds = float(os.environ.get("LAG_INPUT_TRANSFER_SECONDS", "0"))
    if not math.isfinite(transfer_seconds) or transfer_seconds < 0:
        raise ValueError("Invalid input transfer duration")
    start = time.monotonic() - transfer_seconds
    now = datetime.now(UTC)
    limit = min(request["timeout_seconds"], int((cutoff - now).total_seconds()) + transfer_seconds)
    if limit < 1:
        raise ValueError("Job already past its finish cutoff")
    directory.mkdir(parents=True, exist_ok=True)
    accelerator = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    base = dict(
        job=key,
        attempt=request["attempt"],
        request_sha256=payload_hash(request),
        started_at=(now - timedelta(seconds=transfer_seconds)).isoformat(),
        transfer_seconds=transfer_seconds,
        hardware=accelerator,
        hourly_usd=request["hourly_usd"],
    )
    write_json(ctl / "started.json", base)
    commit()
    cmd = worker_command(request, root, directory)
    state, error = "failed", None
    with (ctl / "worker.log").open("ab", buffering=0) as log:
        proc = subprocess.Popen(cmd, cwd=repo, stdout=log, stderr=log, start_new_session=True)
        try:
            while True:
                elapsed = time.monotonic() - start
                status = proc.poll()
                operational = metadata(directory)
                write_json(
                    ctl / "status.json",
                    {
                        **base,
                        **operational,
                        "elapsed_seconds": elapsed,
                        "estimated_usd": elapsed / 3600 * request["hourly_usd"],
                        "at": utc(),
                    },
                )
                commit()
                if status is not None:
                    if status == 0:
                        state = "complete"
                    else:
                        log.flush()
                        with (ctl / "worker.log").open("rb") as tail:
                            tail.seek(max(0, tail.seek(0, 2) - 4096))
                            message = tail.read().decode(errors="replace")
                        state = (
                            "numerical_failure"
                            if operational.get("failure_type") == "FloatingPointError"
                            or any(
                                x in message.lower()
                                for x in ("floatingpointerror", "nonfinite", "non-finite")
                            )
                            else "failed"
                        )
                        error = f"worker exit {status}"
                    break
                if elapsed >= limit:
                    error = "worker exceeded reserved time or hard cutoff"
                    break
                time.sleep(min(15, max(0.1, limit - elapsed)))
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    seconds = time.monotonic() - start
    result = {
        **base,
        "status": state,
        "error": error,
        "finished_at": utc(),
        "gpu_hours": seconds / 3600,
        "estimated_usd": seconds / 3600 * request["hourly_usd"],
    }
    write_json(receipt, result)
    commit()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    result = run(json.loads(base64.b64decode(args.payload)), args.root, args.repo)
    sys.exit(0 if result["status"] == "complete" else 1)
