"""Audit training displacements and render the 8,192-response Countdown comparison."""

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from maxrl.lag_engine import RunManifest


COUNT_RUNS = [("sorting", seed) for seed in (201, 202)] + [
    ("countdown", seed) for seed in range(101, 106)
]
# The equal-budget comparison charges each arm once for every training draw it uses.
EFFICIENCY = {"C": ("Count", 1e-6), "F32": ("Fresh", 9e-6), "R2": ("Count, twice used", 1e-6)}
STEP_FIELDS = ("gradient_norm", "requested_displacement", "realized_displacement", "success_weight_ess")
SUMMARY_FIELDS = (*STEP_FIELDS, "largest_successful_weight")


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def job_files(root, task, seed, arm):
    prefix = "sort" if task == "sorting" else "cd"
    name = f"{prefix}-{seed}-{arm}"
    manifest = RunManifest(**read(root / "manifests" / (name + ".json")))
    if (manifest.task, manifest.seed, manifest.arm) != (task, seed, arm):
        raise ValueError(f"{name}: unexpected frozen manifest")
    return manifest, root / "jobs" / name


def measured_step(job, manifest, step):
    data = read(job / "steps" / f"{step:06}" / "metrics.json")
    identity = f"lag-window-v1/{manifest.key}/step-{step:06}"
    if (data["manifest_key"], data["step"], data["checkpoint_id"]) != (manifest.key, step, identity):
        raise ValueError(f"{job.name}: mismatched training step {step}")
    return data


def audit_count(root, out):
    rows, summaries = [], []
    for task, seed in COUNT_RUNS:
        manifest, job = job_files(root, task, seed, "C")
        run = []
        for step in range(1, manifest.end + 1):
            data = measured_step(job, manifest, step)
            values = {name: data[name] for name in STEP_FIELDS}
            if any(not math.isfinite(x) or x < 0 for x in values.values()):
                raise ValueError(f"{job.name}: invalid diagnostic at step {step}")
            if not math.isclose(values["requested_displacement"], data["rate"] * values["gradient_norm"]):
                raise ValueError(f"{job.name}: requested displacement differs from LR times gradient norm")
            weights = data["successful_weights"]
            if (weights is None) != (data["success_weight_ess"] == 0):
                raise ValueError(f"{job.name}: successful-weight summary conflicts with ESS")
            maximum = weights["max"] if weights is not None else {}
            run.append(dict(task=task, seed=seed, step=step, learning_rate=data["rate"], **values,
                            largest_successful_weight=maximum.get("weight"),
                            largest_successful_log_weight=maximum.get("log_weight")))
        for field in ("requested_displacement", "realized_displacement"):
            middle = median(r[field] for r in run)
            for row in run:
                row[field + "_run_median"] = middle
                row[field + "_gt_10x_median"] = row[field] > 10 * middle
        rows.extend(run)
        summaries.append(summarize(task, str(seed), run))
    for task in ("sorting", "countdown"):
        summaries.append(summarize(task, "pooled", [r for r in rows if r["task"] == task]))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "count-updates.csv", rows, rows[0])
    write_csv(out / "count-summary.csv", summaries, summaries[0])
    (out / "methods.txt").write_text(
        "Each row represents one completed Count update. The largest successful weight is the largest "
        "exp(current minus behavior full-response log probability) among reward-one responses. The "
        "success-weight ESS is the squared sum of those weights divided by their sum of squares. "
        "An empty weight cell denotes no representable raw value. Its log value is retained when present.\n\n"
        "Requested displacement is learning rate times the pre-update full gradient norm. Realized "
        "displacement is the L2 distance measured after rounded FP32 SGD. Matched arms copy Count’s "
        "requested length for the same seed and update. They use their own gradients for direction. "
        "Both flags use a strict threshold of ten times the corresponding median within the full Count run. "
        "Pooled rows summarize individual updates within each task and count these same within-run flags.\n"
    )
    return rows


def summarize(task, seed, rows):
    summary = dict(task=task, seed=seed, updates=len(rows))
    for name in SUMMARY_FIELDS:
        data = [r[name] for r in rows if r[name] is not None]
        summary[name + "_median"] = median(data) if data else None
        summary[name + "_max"] = max(data, default=None)
    for name in ("requested_displacement", "realized_displacement"):
        summary[name + "_flags"] = sum(r[name + "_gt_10x_median"] for r in rows)
    return summary


def efficiency(root, out, *, combined=None):
    rows, coverage = [], []
    for arm, (_, lr) in EFFICIENCY.items():
        for seed in range(101, 106):
            manifest, job = job_files(root, "countdown", seed, arm)
            available = []
            for step in manifest.validation_steps:
                path = job / "validation" / f"{step:06}.json"
                if not path.exists():
                    continue
                v = read(path)
                # Positive-step validation records and budget counters must refer to the same checkpoint.
                if v["step"] != step or not 0 <= v["pass1"] <= 1:
                    raise ValueError(f"{path}: invalid validation record")
                if step:
                    train = measured_step(job, manifest, step)
                    keys = ("checkpoint_id", "responses", "tokens")
                    if any(v[k] != train[k] for k in keys) or train["rate"] != lr:
                        raise ValueError(f"{path}: checkpoint, cost or learning rate differs from training")
                expected = 256 * ((step + 1) // 2 if arm == "R2" else step)
                if v["responses"] != expected or not isinstance(v["tokens"], int) or v["tokens"] < 0:
                    raise ValueError(f"{path}: unexpected cumulative training acquisition")
                if step == 0 and v["tokens"] != 0:
                    raise ValueError(f"{path}: nonzero baseline acquisition")
                available.append(step)
                rows.append(dict(seed=seed, arm=arm, learning_rate=lr, step=step,
                                 unique_training_responses=v["responses"], nonpadding_training_tokens=v["tokens"],
                                 validation_pass1=v["pass1"], checkpoint_id=v["checkpoint_id"]))
            coverage.append(dict(seed=seed, arm=arm, target_step=manifest.end, available_validation_steps=" ".join(map(str, available)),
                                 equal_budget_endpoint_available=manifest.end in available))
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        write_csv(stage / "validation.csv", rows,
                  ("seed", "arm", "learning_rate", "step", "unique_training_responses", "nonpadding_training_tokens",
                   "validation_pass1", "checkpoint_id"))
        write_csv(stage / "coverage.csv", coverage, coverage[0])
        render_efficiency(rows, coverage, stage, combined=combined)
        (stage / "methods.txt").write_text(
            "Each curve is one seed and arm from a common Count-96 parent for that seed. Validation pass@1 "
            "uses the live policy. The axes use cumulative standalone training acquisition from each validation "
            "artifact. Archived candidates count once for each method using them, and R2 reuses them in its "
            "second update. Validation draws are excluded. The 8,192-response points are local update 32 for "
            "Count and Fresh and update 64 for twice-used Count. Blank coverage means validation has not been "
            "observed locally. No point is filled from an assumed learning curve.\n"
        )
        for source in stage.iterdir():
            target = out / source.name
            if not target.exists() or source.read_bytes() != target.read_bytes():
                os.replace(source, target)


def render_efficiency(rows, coverage, out, *, combined=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    from maxrl.lag_analysis import METHOD_STYLES

    ink, muted = "#19323d", "#4c6069"
    method = {"C": "C", "F32": "Fresh", "R2": "R2"}
    by_run = defaultdict(list)
    for r in rows:
        by_run[r["arm"], r["seed"]].append(r)
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 5.8), sharey=True)
    for ax, x, xlabel in zip(axes, ("unique_training_responses", "nonpadding_training_tokens"),
                            ("Unique training responses", "Generated training tokens (millions)"), strict=True):
        for (arm, seed), group in by_run.items():
            budget = [r[x] for r in group]
            color, marker, linestyle = METHOD_STYLES[method[arm]]
            ax.plot(budget, [r["validation_pass1"] for r in group], color=color, marker=marker,
                    linestyle=linestyle, markersize=3.5, linewidth=1.2, alpha=.82)
        ax.set_xlabel(xlabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#b8c5c9")
        ax.tick_params(labelsize=9, color="#a9b9bd", labelcolor=muted)
        ax.grid(axis="y", color="#dbe2e4", linewidth=.65)
    axes[0].set_ylabel("Validation pass@1")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_xticks([0, 2048, 4096, 6144, 8192], ["0", "2,048", "4,096", "6,144", "8,192"])
    axes[0].axvline(8192, color=".5", ls=":", linewidth=.8, zorder=0)
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1e6:g}"))
    labels = []
    for arm, (name, lr) in EFFICIENCY.items():
        color, marker, linestyle = METHOD_STYLES[method[arm]]
        labels.append(Line2D([], [], color=color, marker=marker, linestyle=linestyle, markersize=4,
                             label=f"{name} · LR {lr:.0e}"))
    fig.text(.045, .968, "Countdown validation from the Count-96 fork", fontsize=20,
             weight="bold", color=ink, va="top")
    fig.text(.046, .875, "Each curve follows one seed as it uses its training-response and token budgets.",
             fontsize=10.8, color=muted, va="top")
    fig.legend(handles=labels, loc="upper left", bbox_to_anchor=(.038, .82), frameon=False, ncols=3)
    finished = []
    for arm, (name, _) in EFFICIENCY.items():
        seeds = [str(c["seed"]) for c in coverage if c["arm"] == arm and c["equal_budget_endpoint_available"]]
        label = "101–105" if len(seeds) == 5 else ", ".join(seeds) or "none"
        finished.append(f"{name} ({label})")
    fig.text(.046, .076, "At 8,192 draws, the one-use arms reach update 32 and twice-used Count reaches update 64.",
             fontsize=9.3, color=muted)
    fig.text(.046, .034, "Seeds with endpoints   " + "   ·   ".join(finished), fontsize=9.3, color=muted)
    fig.subplots_adjust(left=.085, right=.975, bottom=.225, top=.716, wspace=.15)
    fig.savefig(out / "validation-efficiency.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "validation-efficiency.png", dpi=180)
    if combined is not None:
        combined.savefig(fig)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--only", choices=("step-length", "efficiency"))
    args = parser.parse_args()
    if args.only != "efficiency":
        audit_count(args.artifacts, args.artifacts / "analysis" / "step-length")
    if args.only != "step-length":
        efficiency(args.artifacts, args.artifacts / "analysis" / "efficiency")


if __name__ == "__main__":
    main()
