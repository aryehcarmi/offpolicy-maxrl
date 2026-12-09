import csv
from dataclasses import asdict
import json

import pytest

from maxrl.lag_engine import RunManifest
from scripts import lag_count_audit as audit


def test_count_audit_uses_success_weights_and_flags_against_each_run(tmp_path, monkeypatch):
    seeds = (101, 102)
    monkeypatch.setattr(audit, "COUNT_RUNS", [("countdown", s) for s in seeds])
    (tmp_path / "manifests").mkdir()
    for seed, scale in zip(seeds, (1, 100), strict=True):
        run = f"cd-{seed}-C"
        manifest = RunManifest("countdown", "C", seed, "a" * 40, {})
        (tmp_path / "manifests" / (run + ".json")).write_text(json.dumps(asdict(manifest)))
        for step in range(1, 33):
            norm = {30: 10, 31: 11}.get(step, 1) * scale
            path = tmp_path / "jobs" / run / "steps" / f"{step:06}"
            path.mkdir(parents=True)
            (path / "metrics.json").write_text(json.dumps(dict(
                manifest_key=manifest.key, checkpoint_id=f"lag-window-v1/{manifest.key}/step-{step:06}",
                step=step, rate=1., gradient_norm=norm, requested_displacement=norm,
                realized_displacement=scale * (11 if step == 32 else 1),
                successful_weights={"max": {"log_weight": 0., "weight": 1.}} if step != 29 else None,
                all_weights={"max": {"weight": 9999.}}, success_weight_ess=0. if step == 29 else 2.
            )))
    out = tmp_path / "out"
    rows = audit.audit_count(tmp_path, out)
    assert len(rows) == 64 and all(r["largest_successful_weight"] in (1., None) for r in rows)
    assert all(r["largest_successful_weight"] is None for r in rows if r["step"] == 29)
    assert [(r["seed"], r["step"]) for r in rows if r["requested_displacement_gt_10x_median"]] == [(101, 31), (102, 31)]
    assert [(r["seed"], r["step"]) for r in rows if r["realized_displacement_gt_10x_median"]] == [(101, 32), (102, 32)]
    with (out / "count-summary.csv").open() as stream:
        pooled = next(r for r in csv.DictReader(stream) if r["seed"] == "pooled" and r["task"] == "countdown")
    assert int(pooled["updates"]) == 64 and int(pooled["requested_displacement_flags"]) == 2
    path = tmp_path / "jobs" / run / "steps/000031/metrics.json"
    data = json.loads(path.read_text())
    data["checkpoint_id"] = "different"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="mismatched training step"):
        audit.audit_count(tmp_path, out)
