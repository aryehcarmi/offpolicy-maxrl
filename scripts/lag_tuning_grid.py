"""Reproduce the controlled matrix's seed-17 validation tuning grid."""
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

METHODS = ("Fresh", "Count", "SNIS", "Uncorrected")
RATES = (1.5e-7, 3e-7, 1e-6, 3e-6, 9e-6)
UPDATES = (64, 80, 96)
LABEL = "tuning seed, validation"
EXPLORATORY = {"count-seed17-lr-1.5e-6": (1.5e-6, "*"), "count-seed17-lr-2e-6": (2e-6, "X")}
EXPLORATORY_LABEL = "added Dec 7, exploratory"


def tuning_grid(records):
    cells = defaultdict(dict)
    for row in records:
        if (row["split"], row["stage"], row["seed"], row["experiment"]) != (
            "validation", "tune", "17", "controlled_matrix"
        ):
            continue
        method, rate, step = row["method"], float(row["learning_rate"]), int(row["training_step"])
        if step not in UPDATES:
            continue
        if method not in {name.lower() for name in METHODS} or rate not in RATES:
            raise ValueError(f"Unexpected tuning cell {(method, rate)}")
        cell = cells[method, rate]
        if step in cell or row["measurement_status"] != "complete":
            raise ValueError(f"Duplicate or incomplete tuning record {(method, rate, step)}")
        score = float(row["pass@1"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid validation pass@1")
        cell[step] = score
    result = []
    for rate in RATES:
        for method in METHODS:
            cell = cells[method.lower(), rate]
            if set(cell) != set(UPDATES):
                raise ValueError(f"Missing validation update for {method} at {rate:g}")
            result.append({"seed": 17, "method": method, "learning_rate": rate,
                           **{f"pass1_step_{s}": cell[s] for s in UPDATES},
                           "mean_validation_pass1": fmean(cell.values())})
    return result


def exploratory_points(summary):
    points = []
    for job, (rate, marker) in EXPLORATORY.items():
        row = summary.get("runs", {}).get(job)
        state = row["status"] if row else "awaiting submission"
        scores = {}
        if row:
            if (row["job"], row["seed"], row["method"], row["lr"]) != (job, 17, "count", rate):
                raise ValueError("Exploratory result differs from its registered tuning cell")
            scores = {int(s): value for s, value in row["validation"].items()}
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in scores.values()):
                raise ValueError("Invalid exploratory validation pass@1")
        mean = fmean(scores[s] for s in UPDATES) if all(s in scores for s in UPDATES) else None
        points.append((rate, marker, state, mean))
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exploratory", type=Path, help="Independent two-run progress report")
    args = parser.parse_args()
    with args.metrics.open(newline="") as stream:
        grid = tuning_grid(csv.DictReader(stream))
    report = args.exploratory or args.out.parent / "exploratory-count/summary.json"
    points = exploratory_points(json.loads(report.read_bytes()) if report.exists() else {})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "grid.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(grid)
    lines = [f"# {LABEL}", "", "Mean validation pass@1 (%) at updates 64, 80 and 96. "
             "Seed 17 is the only tuning seed, so each pooled estimate equals its seed-17 estimate.",
             "", "| Learning rate | " + " | ".join(METHODS) + " |", "|---:|---:|---:|---:|---:|"]
    for rate in RATES:
        scores = [x["mean_validation_pass1"] for x in grid if x["learning_rate"] == rate]
        lines.append(f"| {rate:g} | " + " | ".join(f"{100*v:.3f}" for v in scores) + " |")
    (args.out / "grid.md").write_text("\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(8.0, 5.0), layout="constrained")
    for method, marker in zip(METHODS, ("o", "s", "^", "D"), strict=True):
        scores = [x["mean_validation_pass1"] * 100 for x in grid if x["method"] == method]
        ax.plot(RATES, scores, marker=marker, label=method)
    ax.set(xscale="log", xlabel="Learning rate", ylabel="Mean validation pass@1 (%)", title=LABEL)
    ax.set_xticks(RATES, [f"{rate:g}" for rate in RATES])
    ax.minorticks_off()
    ax.grid(axis="y", alpha=.25)
    original_legend = ax.legend(frameon=False, ncols=2, loc="upper left")
    ax.add_artist(original_legend)
    handles = []
    for rate, marker, status, mean in points:
        if mean is not None:
            ax.scatter([rate], [mean * 100], marker=marker, s=115, facecolor="#862e58", edgecolor="white",
                       linewidth=.65, zorder=5, label=EXPLORATORY_LABEL)
        description = f"{rate:g}" if mean is not None else f"{rate:g} · {status}"
        handles.append(Line2D([], [], marker=marker, markersize=9, linestyle="none", color="#862e58",
                              label=description))
    ax.legend(handles=handles, title=EXPLORATORY_LABEL, frameon=False, ncols=2,
              loc="upper center", bbox_to_anchor=(.5, -.18))
    with NamedTemporaryFile(dir=args.out, suffix=".png", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        fig.savefig(temp, dpi=180)
        os.replace(temp, args.out / "grid.png")
    finally:
        temp.unlink(missing_ok=True)
        plt.close(fig)


if __name__ == "__main__":
    main()
