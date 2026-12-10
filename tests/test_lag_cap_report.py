import csv
from datetime import datetime, timezone
import json
import math

import pytest

from scripts import lag_cap_report as cap
from tools.exploratory_count.cap_diagnostics import weight_summary
from tools.exploratory_count.capped import identity


class MemoryVolume(dict):
    def read_file(self, key):
        if key not in self:
            raise FileNotFoundError(key)
        return [self[key]]


def encoded(data):
    return json.dumps(data).encode()


def put_log(volume, path, rows):
    volume[path] = b"".join(encoded(row) + b"\n" for row in rows)


def run_inputs():
    job, rate = next(iter(cap.RATES.items()))
    receipt = identity(job, "fc-test", "a" * 64, "b" * 64)
    binding = cap.binding_for(receipt, job)
    state = dict(**binding, status="running", attempt=1, updated_at=datetime.now(timezone.utc).isoformat())
    return job, rate, binding, state


def step_row(logs, rate):
    raw, raw_logs = weight_summary(logs)
    used, used_logs = weight_summary([min(math.log(2), v) for v in logs])
    return dict(step=1, learning_rate=rate, gradient_norm=5, requested_displacement=5*rate, realized_displacement=4.9*rate,
                largest_successful_weight=raw["max"], largest_successful_log_weight=raw_logs["max"],
                successful_responses=len(logs), cap=2., successful_weights_clipped=sum(v > math.log(2) for v in logs),
                successful_weights_raw=raw, successful_log_weights_raw=raw_logs,
                successful_weights_used=used, successful_log_weights_used=used_logs)


def test_cap_report_writes_measured_update_and_binds_the_registered_attempt(tmp_path):
    job, rate, binding, state = run_inputs()
    volume, prefix = MemoryVolume(), f"count-cap/{job}"
    volume[f"count-cap/claims/{job}.json"] = encoded(binding)
    volume[f"{prefix}/status.json"] = encoded(state)
    out = f"{prefix}/attempt-1/output"
    volume[out+"/run.json"] = encoded(dict(config={"method":"count_cap","lr":rate}, manifest_sha256=cap.SPLIT_SHA))
    d = step_row([0., math.log(8)], rate)
    put_log(volume, out+"/step-length.jsonl", [d])
    put_log(volume, out+"/metrics.jsonl", [dict(split="validation", step=0, **{"pass@1":.125}),
            dict(split="train",step=1, gradient_norm=5., successful_weights={"max":{"log_weight":math.log(8)}})])
    run = cap.observe(volume, job, binding, {}, {})
    cap.save_reports(tmp_path,{job:run})
    with (tmp_path/"per-update.csv").open() as f:
        row, = csv.DictReader(f)
    assert row["label"] == "added Dec 7, exploratory" and row["attempt"] == "1"
    assert float(row["raw_mean"]) == pytest.approx(4.5) and float(row["used_mean"]) == pytest.approx(1.5)
    assert float(row["raw_p99"]) == pytest.approx(7.93) and float(row["used_p99"]) == pytest.approx(1.99)
    assert float(row["used_ess"]) == pytest.approx(9/5) and float(row["raw_ess"]) == pytest.approx(81/65)
    assert float(row["sgd_step_length"]) == 5*rate and float(row["realized_step_length"]) == 4.9*rate
    assert row["successful_weights_clipped"] == "1"
    assert json.loads((tmp_path/"summary.json").read_text())["runs"][job]["validation"] == {"0":.125}
    volume[f"{prefix}/status.json"] = encoded({**state, "attempt":2})
    with pytest.raises(ValueError, match="previous optimization history"):
        cap.observe(volume, job, binding, {}, {})


def test_weight_statistics_preserve_overflow_and_empty_groups():
    flat = cap.weight_columns(step_row([900.], 3e-6))
    assert flat["raw_max"] is None and flat["log_raw_max"] == 900. and flat["used_max"] == 2
    empty = cap.weight_columns(step_row([], 3e-6))
    assert empty["raw_ess"] == empty["used_ess"] == 0 and empty["used_mean"] is None
    d = step_row([0.], 3e-6)
    d["successful_weights_used"]["max"] = 3
    with pytest.raises(ValueError, match="exceeds cap"):
        cap.weight_columns(d)


def test_completes_after_all_steps_and_all_validation_exports_for_second_attempt():
    job, rate, binding, state = run_inputs()
    failure = {"type": "PermissionError", "phase": "validation", "target_step": 0}
    prefix = f"count-cap/{job}"
    volume = MemoryVolume({
        f"count-cap/claims/{job}.json": encoded(binding),
        f"{prefix}/status.json": encoded({**state, "status": "complete", "attempt": 2,
                                          "attempt_failures": {"1": failure}}),
    })
    output = f"{prefix}/attempt-2/output"
    volume[output + "/run.json"] = encoded(dict(config={"method": "count_cap", "lr": rate},
                                                 manifest_sha256=cap.SPLIT_SHA))
    put_log(volume, output + "/step-length.jsonl", [
        {**step_row([], rate), "step": step} for step in range(1, 97)
    ])
    events = [dict(step=step, split="train", gradient_norm=5, successful_weights=None) for step in range(1, 97)]
    events.extend({"step": step, "split": "validation", "pass@1": .25} for step in range(0, 97, 16))
    put_log(volume, output + "/metrics.jsonl", events)
    result = cap.observe(volume, job, binding, {}, {})
    assert result["status"] == "complete" and result["first_attempt"]["failure"] == failure
    assert len(result["updates"]) == 96 and {d["attempt"] for d in result["updates"]} == {2}
    put_log(volume, output + "/metrics.jsonl", events[:-1])
    result = cap.observe(volume, job, binding, {}, {}, inspect_call=lambda _: "SUCCESS")
    assert result["status"] == "awaiting final export"


def test_all_output_pending_before_submission(tmp_path):
    from pathlib import Path
    assert not cap.refresh(Path(__file__).resolve().parents[1],tmp_path)
    published = json.loads((tmp_path/"summary.json").read_text())
    assert published["label"] == "added Dec 7, exploratory" and set(published["runs"]) == set(cap.RATES)
    assert {r["status"] for r in published["runs"].values()} == {"awaiting submission"}
    with (tmp_path/"per-update.csv").open() as f:
        assert list(csv.DictReader(f)) == []
