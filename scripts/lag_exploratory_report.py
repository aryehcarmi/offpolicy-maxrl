"""Collect just the two registered exploratory Count jobs without submitting work."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from scripts.lag_tuning_grid import EXPLORATORY, UPDATES

APP = "countdown-count-exploratory-tuning-v1"
PROFILE = "second-modal"
SOURCE = "8f790ec207578a13dffa0eaa422cdafffe02d090"
SPLIT_SHA = "abdb27fbeeefdae2c9f6cce441811af401e07937f9b6bd4693f8a5cabb556186"
AGENT = "org.maxrl.exploratory-count-readout"
TERMINAL = {"complete", "failed", "output unavailable"}
FAILURES = {"FAILURE", "INIT_FAILURE", "TERMINATED", "TIMEOUT"}


def read(path):
    return json.loads(path.read_bytes())


def publish(path, content):
    if path.is_file() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(content)
        temp = Path(handle.name)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def volume_file(volume, path):
    try:
        return b"".join(volume.read_file(path))
    except FileNotFoundError:
        return None


def json_file(volume, path):
    data = volume_file(volume, path)
    return json.loads(data) if data is not None else None


def json_lines(data):
    # The next snapshot includes an update whose last line is still being written.
    return [json.loads(line) for line in (data or b"").splitlines(keepends=True) if line.endswith(b"\n")]


def assert_fields(row, expected):
    for field, value in expected.items():
        if row.get(field) != value:
            raise ValueError(f"Unexpected {field} in exploratory run binding")


def new_row(job, rate):
    return dict(job=job, seed=17, method="count", lr=rate, status="awaiting submission",
                validation={}, updates=[], source_commit=SOURCE)


def check_receipt(row, receipt):
    assert_fields(receipt, {k:row[k] for k in ("job","seed","method","lr","source_commit")})
    assert_fields(receipt, dict(profile=PROFILE, workspace="aryehcarmi", app=APP, volume=APP))
    if not isinstance(receipt["call_id"], str) or not receipt["call_id"].startswith("fc-"):
        raise ValueError("Invalid Modal function call ID in local launch receipt")
    return {k:receipt[k] for k in ("job","seed","method","lr","source_commit","call_id","tooling_sha256",
                                   "profile","workspace","app","volume")}


def parse_events(lines):
    validation, steps = {}, {}
    for event in lines:
        split, step = event["split"], event["step"]
        if split == "validation":
            score = event["pass@1"]
            if step not in range(0, 97, 16) or str(step) in validation or not 0 <= score <= 1:
                raise ValueError("Unexpected exploratory validation row")
            validation[str(step)] = score
        elif split == "train":
            if step != len(steps) + 1 or step > 96:
                raise ValueError("Training steps are not consecutive")
            steps[step] = event
        else:
            raise ValueError("Unexpected split in exploratory training log")
    return validation, steps


def call_state(call_id):
    import modal
    nodes = modal.FunctionCall.from_id(call_id).get_call_graph()
    return next((node.status.name for node in nodes if node.function_call_id == call_id), "PENDING")


def update_rows(diagnostics, metrics, rate):
    output = []
    for step, d in enumerate(diagnostics, 1):
        if step > 96 or d["step"] != step or d["learning_rate"] != rate:
            raise ValueError("Wrong exploratory displacement step or learning rate")
        norm, target, actual = (d[k] for k in ("gradient_norm","requested_displacement","realized_displacement"))
        if (any(not math.isfinite(x) or x < 0 for x in (norm, target, actual))
                or not math.isclose(target, rate * norm, rel_tol=1e-6, abs_tol=1e-15)):
            raise ValueError("Invalid measured or requested SGD displacement")
        weight, log = d["largest_successful_weight"], d["largest_successful_log_weight"]
        successes = d["successful_responses"]
        if type(successes) is not int or not 0 <= successes <= 256 or (
                (successes == 0) != (log is None) or (log is not None and not math.isfinite(log))
                or (log is None and weight is not None)
                or (weight is not None and (weight < 0 or not math.isfinite(weight)))):
            raise ValueError("Invalid successful-response weight summary")
        m = metrics.get(step)
        if m:
            maximum = (m["successful_weights"] or {}).get("max") or {}
            if (not math.isclose(norm, m["gradient_norm"], rel_tol=1e-6, abs_tol=1e-12)
                    or maximum.get("log_weight") != log):
                raise ValueError("Step diagnostic differs from training metrics")
        state = "no successful responses" if successes == 0 else "overflow" if weight is None else "finite"
        output.append(dict(update=step, gradient_norm=norm, sgd_step_length=target, realized_step_length=actual,
                           largest_successful_weight=weight, largest_successful_log_weight=log, weight_status=state))
    return output


def observe(volume, receipt, row, prior, config, inspect_call=call_state):
    binding = check_receipt(row, receipt)
    row.update(call_id=binding["call_id"], tooling_sha256=binding["tooling_sha256"], status="submitted")
    if prior.get("call_id") not in (None, binding["call_id"]):
        raise ValueError("Previously bound Modal call ID changed")
    if prior.get("status") in TERMINAL:
        return prior
    job = row["job"]
    claim = json_file(volume, f"claims/{job}.json")
    status = None
    run = None
    complete_data = False
    if claim is not None:
        assert_fields(claim, binding)
        status = json_file(volume, f"{job}/status.json")
        if status:
            assert_fields(status, binding)
            row["status"] = status["status"]
            if row["status"] not in {"running", "complete", "failed"}:
                raise ValueError("Unexpected remote exploratory job status")
            if status.get("updated_at"):
                row["worker_updated_at"] = status["updated_at"]
        run = json_file(volume, f"{job}/output/run.json")
        if run:
            if run["config"] != {**config, "lr":row["lr"]} or run["manifest_sha256"] != SPLIT_SHA:
                raise ValueError("Exploratory config or split differs from the original tuning study")
            row["validation"], metrics = parse_events(json_lines(volume_file(volume, f"{job}/output/metrics.jsonl")))
            diagnostics = json_lines(volume_file(volume, f"{job}/output/step-length.jsonl"))
            row["updates"] = update_rows(diagnostics, metrics, row["lr"])
            complete_data = (set(map(int, row["validation"])) == set(range(0,97,16)) and
                             len(row["updates"]) == len(metrics) == 96)
    if row["status"] == "complete" and complete_data:
        return row
    if row["status"] == "running" and row.get("worker_updated_at"):
        age = datetime.now(timezone.utc) - datetime.fromisoformat(row["worker_updated_at"])
        if 0 <= age.total_seconds() <= 300:
            return row
    # A preemption or container startup failure may leave no terminal status on the Volume.
    provider = "reported failure" if row["status"] == "failed" else inspect_call(binding["call_id"])
    row["provider_status"] = provider
    if row["status"] == "failed" or provider in FAILURES:
        failure = json_file(volume, f"{job}/output/failure.json") if claim else None
        row["status"] = "failed"
        row["failure"] = {k:failure[k] for k in ("type", "phase", "target_step", "message")
                          if failure and k in failure} or {"provider_status":provider,
                          "reason":(status or {}).get("error","Remote call failed")}
    elif provider == "SUCCESS" or row["status"] == "complete":
        if complete_data and provider == "SUCCESS":
            row["status"] = "complete"
        else:
            row["final_reads"] = prior.get("final_reads", 0) + 1
            row["status"] = "output unavailable" if row["final_reads"] >= 3 else "awaiting final export"
    return row


def save_reports(out, rows):
    summary = {"profile":PROFILE, "app":APP, "volume":APP, "runs":rows}
    publish(out / "summary.json", (json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
    fields = ["job","seed","lr","update","gradient_norm","sgd_step_length","realized_step_length",
              "largest_successful_weight","largest_successful_log_weight","weight_status"]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for r in rows.values():
        for step in r["updates"]:
            writer.writerow({**{k:r[k] for k in ("job","seed","lr")}, **step})
    publish(out / "per-update.csv", stream.getvalue().encode())
    lines = ["# Exploratory Count tuning", "",
             "| Learning rate | State | Updates measured | pass@1 at 64 | pass@1 at 80 | pass@1 at 96 | Mean pass@1 | Largest successful weight |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows.values():
        scores = [r["validation"].get(str(s)) for s in UPDATES]
        largest = max((u for u in r["updates"] if u["largest_successful_log_weight"] is not None),
                      key=lambda u:u["largest_successful_log_weight"], default=None)
        weight = "—" if largest is None else (f"{largest['largest_successful_weight']:.6g}" if
                 largest["largest_successful_weight"] is not None else f"overflow (log {largest['largest_successful_log_weight']:.6g})")
        vals = [*scores, statistics.fmean(scores) if all(s is not None for s in scores) else None]
        lines.append(f"| {r['lr']:g} | {r['status']} | {len(r['updates'])} / 96 | " +
                     " | ".join("—" if s is None else f"{s:.3%}" for s in vals) + f" | {weight} |")
    lines.extend(["", "Each validation mean uses seed 17 at updates 64, 80 and 96. "
                  "The per-update file reports the measured parameter displacement, the SGD target (learning rate × gradient norm), "
                  "and the maximum importance weight among successful responses.", "",
                  "[Per-update measurements](per-update.csv) · [Learning-rate plot](../learning-rate-grid/grid.png)"])
    for r in rows.values():
        if r.get("failure"):
            lines.extend(["", f"{r['job']} failed. " + str(r["failure"])])
    publish(out / "report.md", ("\n".join(lines) + "\n").encode())


def refresh(repo, out):
    summary_path = out / "summary.json"
    previous = read(summary_path).get("runs", {}) if summary_path.exists() else {}
    tune = json.loads(subprocess.check_output(["git", "-C", repo, "show", SOURCE + ":configs/tune.json"]))
    volume = None
    rows = {}
    for job, (rate, _) in EXPLORATORY.items():
        row = new_row(job, rate)
        local = out / "launch" / (job + ".json")
        prior = previous.get(job, {})
        if local.exists():
            receipt = read(local)
            check_receipt(row, receipt)
            if prior.get("call_id") not in (None, receipt["call_id"]):
                raise ValueError("Previously bound Modal call ID changed")
            if prior.get("status") in TERMINAL:
                row = prior
            else:
                if volume is None:
                    os.environ["MODAL_PROFILE"] = PROFILE
                    import modal
                    volume = modal.Volume.from_name(APP, create_if_missing=False)
                    volume.hydrate()
                row = observe(volume, receipt, row, prior, tune)
        elif prior.get("call_id"):
            raise ValueError("Previously registered launch receipt is missing")
        rows[job] = row
    save_reports(out, rows)
    signature = json.dumps([(r["status"], [r["validation"].get(str(s)) for s in UPDATES]) for r in rows.values()])
    grid = out.parent / "learning-rate-grid"
    marker = out / ".grid-state"
    if not marker.exists() or marker.read_text() != signature or not (grid / "grid.png").exists():
        env = {**os.environ, "PYTHONPATH":os.pathsep.join(map(str,(repo,repo/"src"))), "MPLBACKEND":"Agg"}
        subprocess.run([repo / ".venv/bin/python", "-m", "scripts.lag_tuning_grid", "--metrics",
                        repo / "results/matrix/metrics.csv", "--out", grid, "--exploratory", summary_path],
                       check=True, cwd=repo, env=env)
        publish(marker, signature.encode())
    return all(r["status"] in TERMINAL for r in rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--launchd", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        done = refresh(args.repo.resolve(), out)
        if done and args.launchd:
            note = out / "notification.json"
            if not note.exists():
                runs = read(out / "summary.json")["runs"]
                message = ", ".join(f"{r['lr']:g} {r['status']}" for r in runs.values())
                script = 'on run argv\ndisplay notification (item 1 of argv) with title "Exploratory Count results"\nend run'
                subprocess.run(["/usr/bin/osascript", "-e", script, message], check=True)
                publish(note, json.dumps({"at":datetime.now(timezone.utc).isoformat(),"message":message}).encode())
            (Path.home() / "Library/LaunchAgents" / (AGENT + ".plist")).unlink(missing_ok=True)
            subprocess.run(["/bin/launchctl","bootout",f"gui/{os.getuid()}/{AGENT}"], check=False)


if __name__ == "__main__":
    main()
