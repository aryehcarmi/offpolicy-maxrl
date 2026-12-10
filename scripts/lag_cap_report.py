"""Read the two exploratory capped-Count runs from Modal without dispatching training."""
import argparse
import csv
from datetime import datetime, timezone, timedelta
import fcntl
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess

from scripts.lag_exploratory_report import (
    FAILURES, SOURCE, SPLIT_SHA, assert_fields, call_state, json_file, json_lines, parse_events,
    publish, read, update_rows, volume_file,
)
from scripts.lag_tuning_grid import EXPLORATORY_LABEL, UPDATES
from tools.exploratory_count.capped import APP, PREFIX, RATES, VOLUME
from tools.exploratory_count.launch import PROFILE, TRAINER_COMMIT, WORKSPACE

CAP = 2.0
AGENT = "org.maxrl.exploratory-count-cap-readout"
STATS = ("min", "mean", "median", "p99", "max")
TERMINAL = {"complete", "failed", "output unavailable"}
FIELDS = (
    "label", "job", "seed", "method", "lr", "cap", "attempt", "update", "gradient_norm",
    "sgd_step_length", "realized_step_length", "successful_responses", "successful_weights_clipped",
    *(f"{kind}_{stat}" for kind in ("raw", "used") for stat in (*STATS, "ess")),
    *(f"log_{kind}_{stat}" for kind in ("raw", "used") for stat in STATS),
)


def binding_for(receipt, job):
    expected = dict(job=job, seed=17, method="count_cap", lr=RATES[job], cap=CAP,
                    source_commit=SOURCE, trainer_commit=TRAINER_COMMIT, profile=PROFILE,
                    workspace=WORKSPACE, app=APP, volume=VOLUME)
    assert_fields(receipt, expected)
    for key in ("staged_source_sha256", "tooling_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", receipt.get(key, "")):
            raise ValueError(f"Missing {key} for {job}")
    if not receipt.get("call_id", "").startswith("fc-"):
        raise ValueError(f"Missing Modal call ID for {job}")
    return {**expected, **{key: receipt[key] for key in ("call_id", "tooling_sha256", "staged_source_sha256")}}


def weight_columns(d):
    count, clipped = d["successful_responses"], d["successful_weights_clipped"]
    if d["cap"] != CAP or type(clipped) is not int or not 0 <= clipped <= count:
        raise ValueError("Invalid capped success count or weight cap")
    result = dict(successful_responses=count, successful_weights_clipped=clipped)
    for kind in ("raw", "used"):
        weights = d[f"successful_weights_{kind}"]
        logs = d[f"successful_log_weights_{kind}"]
        ess = weights["ess"]
        if not math.isfinite(ess) or (count == 0 and ess != 0) or (count and not 1 - 1e-9 <= ess <= count + 1e-7):
            raise ValueError(f"Invalid {kind} successful-weight ESS")
        result[f"{kind}_ess"] = ess
        for stat in STATS:
            w, log = weights[stat], logs[stat]
            if count == 0:
                if w is not None or log is not None:
                    raise ValueError("Unexpected weight without successful responses")
            else:
                if log is None or not math.isfinite(log):
                    raise ValueError(f"Missing {kind} log {stat}")
                if w is not None and (not math.isfinite(w) or w < 0):
                    raise ValueError(f"Invalid {kind} {stat}")
                if kind == "used" and (w is None or w > CAP + 1e-12):
                    raise ValueError("Effective successful weight exceeds cap")
            result[f"{kind}_{stat}"] = w
            result[f"log_{kind}_{stat}"] = log
    return result


def read_attempt(volume, job, attempt, rate, expected_config):
    prefix = f"{PREFIX}/{job}/attempt-{attempt}/output"
    run = json_file(volume, prefix + "/run.json")
    if not run:
        return {}, [], {}
    if run["config"] != {**expected_config, "method": "count_cap", "lr": rate} or run["manifest_sha256"] != SPLIT_SHA:
        raise ValueError(f"Unexpected frozen configuration or validation split for {job}")
    validation, metrics = parse_events(json_lines(volume_file(volume, prefix + "/metrics.jsonl")))
    diagnostics = json_lines(volume_file(volume, prefix + "/step-length.jsonl"))
    steps = update_rows(diagnostics, metrics, rate)
    for summary, d in zip(steps, diagnostics, strict=True):
        summary.update(weight_columns(d))
        summary["attempt"] = attempt
    return validation, steps, metrics


def observe(volume, job, binding, expected_config, prior, inspect_call=call_state):
    row = {**binding, "status": "submitted", "validation": {}, "updates": [], "attempt": None}
    claim = json_file(volume, f"{PREFIX}/claims/{job}.json")
    state = None
    if claim:
        assert_fields(claim, binding)
        state = json_file(volume, f"{PREFIX}/{job}/status.json")
    complete_outputs = False
    if state:
        assert_fields(state, binding)
        attempt = state["attempt"]
        if type(attempt) is not int or attempt not in (1, 2) or state["status"] not in {"running", "complete", "failed"}:
            raise ValueError(f"Unexpected attempt or status for {job}")
        if attempt == 2:
            if prior.get("attempt") == 1 and prior.get("updates"):
                raise ValueError("A run with recorded updates entered a second attempt")
            old_val, old_steps, old_metrics = read_attempt(volume, job, 1, RATES[job], expected_config)
            if old_steps or old_metrics:
                raise ValueError("Second attempt has previous optimization history")
            row["first_attempt"] = dict(validation=old_val, updates=0, failure=json_file(
                volume, f"{PREFIX}/{job}/attempt-1/output/failure.json") or state.get("attempt_failures", {}).get("1"))
        validation, steps, metrics = read_attempt(volume, job, attempt, RATES[job], expected_config)
        row.update(status=state["status"], validation=validation, updates=steps, attempt=attempt,
                   worker_updated_at=state.get("updated_at"))
        complete_outputs = len(steps) == len(metrics) == 96 and set(map(int, validation)) == set(range(0, 97, 16))
        if row["status"] == "failed":
            recorded = json_file(volume, f"{PREFIX}/{job}/attempt-{attempt}/output/failure.json")
            row["failure"] = recorded or state.get("failure") or state.get("error")
            return row
        if row["status"] == "complete" and complete_outputs:
            return row
        if row["status"] == "running" and row["worker_updated_at"]:
            age = datetime.now(timezone.utc) - datetime.fromisoformat(row["worker_updated_at"])
            if timedelta(0) <= age <= timedelta(minutes=5):
                return row
    provider = inspect_call(binding["call_id"])
    row["provider_status"] = provider
    if provider in FAILURES:
        row.update(status="failed", failure={"provider_status": provider})
    elif provider == "SUCCESS" or row["status"] == "complete":
        if complete_outputs:
            row["status"] = "complete"
        else:
            row["terminal_reads"] = prior.get("terminal_reads", 0) + 1
            row["status"] = "output unavailable" if row["terminal_reads"] >= 3 else "awaiting final export"
    return row


def save_reports(out, runs):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
    writer.writeheader()
    lines = ["# Capped Count tuning", "", EXPLORATORY_LABEL, "",
             "| Rate | Status | Attempt | Measured updates | pass@1 at 64 | pass@1 at 80 | pass@1 at 96 | Mean pass@1 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for row in runs.values():
        metadata = {k: row[k] for k in ("job", "seed", "method", "lr", "cap")}
        for d in row["updates"]:
            writer.writerow({"label": EXPLORATORY_LABEL, **metadata, **d})
        scores = [row["validation"].get(str(s)) for s in UPDATES]
        avg = statistics.fmean(scores) if all(s is not None for s in scores) else None
        fields = [f"{row['lr']:g}", row["status"], str(row.get("attempt") or "—"), f"{len(row['updates'])}/96",
                  *["—" if s is None else f"{s:.3%}" for s in [*scores, avg]]]
        lines.append("| " + " | ".join(fields) + " |")
    lines += ["", "Both runs use tuning seed 17 and cap each successful response’s raw importance weight at 2.",
              "The score is the mean validation pass@1 at updates 64, 80 and 96.",
              "", "[Per-update step lengths and weight statistics](per-update.csv)",
              "", "The requested SGD step length equals learning rate times gradient norm. The realized length is "
              "the measured L2 distance between FP32 parameters before and after the update. Weight statistics "
              "pool the successful candidate responses in that update. Raw weights are exp(current minus sampling "
              "full-response log probability). Used weights are individually capped before computing each summary. "
              "Each ESS is (sum of weights)² divided by the sum of squared weights for its own pool. "
              "The log columns retain values beyond the representable weight range. Zero successes give zero ESS "
              "and blank distribution statistics."]
    for row in runs.values():
        if row.get("failure"):
            lines.extend(["", f"Failure at rate {row['lr']:g}. {row['failure']}"])
    publish(out / "per-update.csv", stream.getvalue().encode())
    publish(out / "report.md", ("\n".join(lines) + "\n").encode())
    snapshot = {"label": EXPLORATORY_LABEL, "runs": runs}
    publish(out / "summary.json", (json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def refresh(repo, out):
    summary = out / "summary.json"
    previous = read(summary)["runs"] if summary.exists() else {}
    tune = json.loads(subprocess.check_output(["git", "-C", repo, "show", SOURCE + ":configs/tune.json"]))
    volume = None
    runs = {}
    for job, rate in RATES.items():
        receipt = out / "launch" / f"{job}.json"
        prior = previous.get(job, {})
        if not receipt.is_file():
            if prior.get("call_id"):
                raise ValueError(f"Launch receipt disappeared for {job}")
            runs[job] = dict(job=job, method="count_cap", seed=17, lr=rate, cap=CAP, status="awaiting submission",
                             validation={}, updates=[])
            continue
        binding = binding_for(read(receipt), job)
        if prior.get("call_id") not in (None, binding["call_id"]):
            raise ValueError(f"Modal call changed for {job}")
        if prior.get("status") in TERMINAL:
            assert_fields(prior, binding)
            runs[job] = prior
            continue
        if volume is None:
            os.environ["MODAL_PROFILE"] = PROFILE
            import modal
            volume = modal.Volume.from_name(VOLUME, create_if_missing=False)
            volume.hydrate()
        runs[job] = observe(volume, job, binding, tune, prior)
    save_reports(out, runs)
    return all(row["status"] in TERMINAL for row in runs.values())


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
            (Path.home() / "Library/LaunchAgents" / (AGENT + ".plist")).unlink(missing_ok=True)
            subprocess.run(["/bin/launchctl", "bootout", f"gui/{os.getuid()}/{AGENT}"], check=False)


if __name__ == "__main__":
    main()
