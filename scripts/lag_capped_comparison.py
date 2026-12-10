"""Compare capped Count with the November seed-17 tuning runs, using validation only."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "study-records/tuning-source"
NOV = SOURCE / "november-tuning"
DEC = SOURCE / "december-capped-tuning"
GRID = REPO / "results/matrix/metrics.csv"
RATES = ("3e-6", "9e-6")
STEPS = tuple(range(0, 97, 16))
TUNING_STEPS = (64, 80, 96)
METRICS = ("pass@1", "pass@8")
MISSING = "November trainer did not record parameter deltas or adjacent checkpoints."
LABEL = "added Dec 7, exploratory"


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(name, rows):
    with (OUT / name).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def rate_name(x):
    return f"{float(x):.0e}".replace("e-0", "e-")


def read_grid():
    panels, attempts = {}, {}
    with GRID.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["split"], row["stage"], row["seed"]) != ("validation", "tune", "17"):
                continue
            key = row["method"], rate_name(row["learning_rate"])
            if key[0] not in ("fresh", "count", "snis") or key[1] not in (*RATES, "1e-6"):
                continue
            step = int(row["training_step"])
            panel = panels.setdefault(key, {})
            assert step not in panel
            assert row["measurement_status"] == "complete"
            assert int(row["pass@1_denominator"]) == 1024 and int(row["pass@8_denominator"]) == 128
            panel[step] = {m: int(row[m + "_numerator"]) / int(row[m + "_denominator"]) for m in METRICS}
            identity = (row["attempt_id"], row["attempt_git_commit"])
            assert attempts.setdefault(key, identity) == identity
    assert all(set(steps) == set(STEPS) for steps in panels.values())
    return panels, attempts


def read_events(path):
    validation, train = {}, {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            step = row["step"]
            if row["split"] == "validation":
                assert step not in validation and row["responses"] == 1024 and row["prompts"] == 128
                validation[step] = {m: row[m] for m in METRICS}
            elif row["split"] == "train":
                assert step not in train
                train[step] = row
            else:
                raise ValueError("Unexpected split in tuning source")
    assert set(validation) == set(STEPS) and set(train) == set(range(1, 97))
    return validation, train


def sources(panels, attempts):
    historical = read_json(NOV / "sources.json")
    assert digest(GRID) == historical["source_index_sha256"]
    december = read_json(DEC / "sources.json")
    provenance = read_json(SOURCE / "package-provenance.json")
    summary = read_json(SOURCE / "capped-summary.json")
    assert summary["label"] == LABEL
    assert {v[1] for v in attempts.values()} == {provenance["november_commit"]}
    base = read_json(NOV / "count-1e-6/output/run.json")
    fields = base["config"].keys() - {"method", "lr"}
    ledger, provenance_rows = {}, []
    validation_only = read_json(NOV / "validation-comparator-metadata.json")
    for name in [*historical["runs"], *validation_only, *("count_cap-" + rate for rate in RATES)]:
        method, rate = name.split("-", 1)
        capped = method == "count_cap"
        if capped:
            directory = DEC / rate
            job = summary["runs"]["count-cap-seed17-lr-" + rate]
            assert job["cap"] == 2 and job["status"] == "complete"
            for file in ["run.json", "metrics.jsonl"]:
                entry = december[f"{rate}/{file}"]
                assert digest(directory / file) == entry["sha256"]
                assert job["call_id"] == entry["call_id"]
            assert job["source_commit"] == provenance["november_commit"]
            assert job["trainer_commit"] == provenance["trainer_commit"]
            assert job["staged_source_sha256"] == provenance["staged_source_sha256"]
            assert job["tooling_sha256"] == provenance["tooling_sha256"]
            identity = job["call_id"]
            trainer_commit = job["trainer_commit"]
        elif name in validation_only:
            directory = NOV / name / "output"
            identity, trainer_commit = attempts[method, rate]
            inventory = read_json(directory.parent / "attempt.json")
            assert identity == inventory["attempt_id"] and trainer_commit == inventory["git_commit"]
            assert digest(directory / "run.json") == inventory["sha256"]["output/run.json"]
        else:
            directory = NOV / name / "output"
            source = historical["runs"][name]
            for file in ["run.json", "metrics.jsonl"]:
                assert digest(directory / file) == source["source_files_sha256"]["output/" + file]
            identity, trainer_commit = attempts[method, rate]
            assert (identity, trainer_commit) == (source["attempt_id"], source["git_commit"])
        meta = read_json(directory / "run.json")
        assert method == meta["config"]["method"] and float(rate) == meta["config"]["lr"]
        assert all(meta["config"][k] == base["config"][k] for k in fields)
        assert all(meta[k] == base[k] for k in ("manifest_sha256", "initial_checkpoint_id", "prompt"))
        assert meta["manifest_sha256"] == provenance["external_image_input_sha256"]["data/manifest.json"]
        for k in ("generation_batch", "score_batch", "dtype", "device"):
            assert meta["runtime"][k] == base["runtime"][k]
        if name in validation_only:
            train = {}
            score_source = "matrix/metrics.csv"
            score_hash = historical["source_index_sha256"]
        else:
            score_source = "original output/metrics.jsonl"
            score_hash = digest(directory / "metrics.jsonl")
            validation, train = read_events(directory / "metrics.jsonl")
            if capped:
                assert all(math.isclose(job["validation"][str(s)], validation[s]["pass@1"]) for s in STEPS)
                panels[method, rate] = validation
                diagnostics = {row["update"]: row for row in job["updates"]}
                assert set(diagnostics) == set(train)
            else:
                assert validation == panels[method, rate]
        for step, row in train.items():
            requested = float(rate) * row["gradient_norm"]
            assert math.isfinite(requested) and requested >= 0
            realized = None
            if capped:
                diag = diagnostics[step]
                assert math.isclose(requested, diag["sgd_step_length"], rel_tol=1e-10)
                realized = diag["realized_step_length"]
                assert realized >= 0 and math.isfinite(realized)
            ledger[method, rate, step] = (row["gradient_norm"], requested, realized)
        provenance_rows.append(dict(seed=17, method=method, rate=rate, attempt_or_call=identity,
            november_base_commit=provenance["november_commit"], trainer_commit=trainer_commit,
            dataset_manifest_sha256=meta["manifest_sha256"], model_revision=meta["config"]["revision"],
            gpu=meta["hardware"]["gpu"], validation_source=score_source, source_metrics_sha256=score_hash))
    return ledger, provenance_rows


def comparison_rows(panels):
    rows = []
    for rate in RATES:
        cap = panels["count_cap", rate]
        for method, ref_rate in (("count", rate), ("count", "1e-6"), ("fresh", rate), ("snis", rate)):
            ref = panels[method, ref_rate]
            for label, checkpoints in [*((str(s), (s,)) for s in STEPS), ("mean_64_80_96", TUNING_STEPS)]:
                row = dict(seed=17, split="validation", focal_method="count_cap", focal_rate=rate,
                           reference_method=method, reference_rate=ref_rate, checkpoint=label, label=LABEL)
                for metric in METRICS:
                    focal = 100 * mean(cap[s][metric] for s in checkpoints)
                    base = 100 * mean(ref[s][metric] for s in checkpoints)
                    row.update({f"capped_{metric}_pct":focal, f"reference_{metric}_pct":base,
                                f"capped_minus_reference_{metric}_pp":focal-base})
                rows.append(row)
    return rows


def step_rows(ledger):
    rows = []
    for method, rate in (("count_cap", "3e-6"), ("count_cap", "9e-6"), ("fresh", "1e-6")):
        for step in range(1, 97):
            norm, req, realized = ledger[method, rate, step]
            ref_norm, ref_req, ref_real = ledger["count", rate, step]
            rows.append(dict(seed=17, update=step, method=method, rate=rate, reference_method="count",
                reference_rate=rate, gradient_norm=norm, reference_gradient_norm=ref_norm,
                requested_displacement=req, reference_requested_displacement=ref_req,
                realized_displacement=realized, reference_realized_displacement=ref_real,
                realized_displacement_source="measured parameter difference" if realized is not None else MISSING,
                reference_realized_displacement_source=MISSING))
    return rows


def main():
    panels, attempts = read_grid()
    ledger, provenance = sources(panels, attempts)
    validation = comparison_rows(panels)
    write_table("validation-checkpoints.csv", [r for r in validation if r["checkpoint"].isdigit()])
    write_table("tuning-score-comparison.csv", [r for r in validation if r["checkpoint"] == "mean_64_80_96"])
    write_table("step-length-by-update.csv", step_rows(ledger))
    write_table("source-coverage.csv", provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Write regenerated tables to this directory.")
    OUT = parser.parse_args().output
    OUT.mkdir(parents=True, exist_ok=True)
    main()
