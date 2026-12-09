"""Refresh Sorting tables and figures from local, validation-only relay exports."""

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

from maxrl.lag_analysis import METHOD_STYLES, verify_evaluation
from maxrl.lag_data import MODEL_REVISION, stable_json
from maxrl.lag_engine import RunManifest
from maxrl.lag_ops import effective_selection
from maxrl.lag_sort import LABELS, make_splits
from tools.sorting_fresh import control as fresh


ARMS = ("C", "Fresh", "SNIS", "M-match", "Oracle-match", "Oracle-shuffle")
MAIN_STEPS = (0, 16, 32, 48, 64)
# Wider open markers remain visible where the matched trajectories coincide.
STYLES = {arm: dict(color=METHOD_STYLES[arm][0], marker=METHOD_STYLES[arm][1],
                    ls=METHOD_STYLES[arm][2], ms=size)
          for arm, size in zip(ARMS, (4, 4, 4.5, 7, 5.5, 6), strict=True)}
for arm in ("M-match", "Oracle-shuffle"):
    STYLES[arm]["markerfacecolor"] = "none"
STYLES[fresh.SERIES] = dict(STYLES["Fresh"], ls=":", ms=6, markerfacecolor="none")


class ValidationPoint(NamedTuple):
    pass1: float
    pass8: float
    low: int
    high: int
    samples: int


def read(path):
    return json.loads(path.read_bytes())


def validate_snapshot(doc, manifest, step, labels):
    checkpoint = (f"Qwen/Qwen3-0.6B@{MODEL_REVISION}" if step == 0
                  else f"lag-window-v1/{manifest.key}/step-{step:06}")
    if doc["step"] != step or doc["checkpoint_id"] != checkpoint:
        raise ValueError("Sorting validation checkpoint does not match the named manifest and step")
    points = verify_evaluation(doc)
    if set(points) != set(labels) or any(row["size"] != 3 for row in points.values()):
        raise ValueError("Sorting export differs from the three-label validation panel")
    for row in points.values():
        if not math.isclose(row["pass8"], 1 - (1 - row["pass1"]) ** 8, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Sorting pass@8 differs from exact per-puzzle success probability")
    return {key: row["pass1"] for key, row in points.items()}


def audit_scores(probabilities, labels):
    median_c = {k for k, v in labels.items() if v == "C"}
    high = {k for k, v in probabilities.items() if v > .90}
    low = sum(value < .01 for value in probabilities.values())
    means = {
        label: fmean(probabilities[key] for key, value in labels.items() if value == label)
        for label in "ABC"
    }
    return means, low, high, median_c


def collect(workspace):
    panel = make_splits(3)["validation"]
    labels = {p.puzzle_id: LABELS[p.numbers.index(sorted(p.numbers)[1])] for p in panel}
    calibration = read(workspace / "jobs/sort-calibrate/calibration.json")
    if (calibration["length"] != 3 or hashlib.sha256(stable_json([p.numbers for p in panel])).hexdigest()
            != calibration["split_sha256"]["validation"]):
        raise ValueError("Reconstructed Sorting validation panel differs from calibration")
    controller = workspace / "controller"
    plan = effective_selection(controller, read(controller / "selected.json"))
    selected = [j for j in plan["jobs"] if j["task"] == "sorting" and j["arm"] in ARMS]
    seeds = sorted({j["seed"] for j in selected if j["seed"] != 17})
    curves, diagnostics, identities = {}, [], []
    for job in sorted(selected, key=lambda j: (j["seed"], ARMS.index(j["arm"]), j["lr"] or 0)):
        seed, arm, name = job["seed"], job["arm"], job["id"]
        expected_name = f"sort-tune-{arm}-{job['lr']:.0e}" if seed == 17 else f"sort-{seed}-{arm}"
        if name != expected_name:
            raise ValueError("Unexpected Sorting job identifier")
        base = workspace / "jobs" / name
        manifest = RunManifest(**read(workspace / "manifests" / (name + ".json")))
        if (manifest.task, manifest.seed, manifest.arm, manifest.lr) != ("sorting", seed, arm, job["lr"]):
            raise ValueError(f"Invalid Sorting manifest for {name}")
        for step in manifest.validation_steps:
            path = base / "validation" / f"{step:06}.json"
            if not path.is_file():
                continue
            doc = read(path)
            probabilities = validate_snapshot(doc, manifest, step, labels)
            means, low, high, median_c = audit_scores(probabilities, labels)
            diagnostics.append(dict(job=name, seed=seed, arm=arm, learning_rate=job["lr"], update=step,
                                    **{f"median_{k}_mean_p": means[k] for k in "ABC"},
                                    median_abc_sum_minus_100_pp=100 * (math.fsum(means.values()) - 1),
                                    **{f"median_{k}_n": sum(v == k for v in labels.values()) for k in "ABC"},
                                    validation_export=str(path.relative_to(workspace))))
            if seed == 17:
                continue
            samples = doc["responses"]
            if type(samples) is not int or samples < 0 or (step == 0) != (samples == 0):
                raise ValueError(f"Invalid cumulative response count for {name} at update {step}")
            curves[seed, arm, step] = ValidationPoint(doc["pass1"], doc["pass8"], low, len(high), samples)
            if arm == "C" and step == 64:
                identities.append(dict(seed=seed, arm="C", update=64, above_90_percent=len(high),
                                       median_C=len(median_c), overlap=len(high & median_c),
                                       only_high=len(high - median_c), only_median_C=len(median_c - high),
                                       identical=high == median_c))
    extra_queue = workspace / fresh.LOCAL_QUEUE
    if extra_queue.is_file():
        from scripts.lag_sort_fresh_queue import validate_local

        queue = read(extra_queue)
        validate_local(workspace, queue)
        for req in queue["requests"]:
            manifest = RunManifest(**req["manifest"])
            for step in manifest.validation_steps:
                path = workspace / "jobs" / req["job"] / "validation" / f"{step:06}.json"
                if path.is_file():
                    doc = read(path)
                    probabilities = validate_snapshot(doc, manifest, step, labels)
                    if doc["responses"] != 256 * step:
                        raise ValueError("Unexpected Fresh response count")
                    _, low, high, _ = audit_scores(probabilities, labels)
                    curves[manifest.seed, fresh.SERIES, step] = ValidationPoint(
                        doc["pass1"], doc["pass8"], low, len(high), doc["responses"])
    return seeds, curves, diagnostics, identities


def endpoint_table(seeds, curves):
    lines = ["| Seed | Arm | Update | Validation export | pass@1 | pass@8 | P(solve) < 1% | P(solve) > 90% |",
             "|---:|---|---:|---|---:|---:|---:|---:|"]
    for seed in seeds:
        for arm in ARMS:
            data = curves.get((seed, arm, 64))
            cells = (f"Available | {data[0]:.2%} | {data[1]:.2%} | {data[2]} | {data[3]}"
                     if data else "Pending | — | — | — | —")
            lines.append(f"| {seed} | {'Count' if arm == 'C' else arm} | 64 | {cells} |")
    return "\n".join(lines) + "\n"


def learning_curve(curves, seed, arm, by_samples):
    """Coordinates for one run. Gaps keep disjoint exports from being connected."""
    x, pass1, pass8 = [], [], []
    last_samples = -1
    for step in MAIN_STEPS:
        point = curves.get((seed, arm, step))
        if point is None:
            x.append(math.nan)
            pass1.append(math.nan)
            pass8.append(math.nan)
            continue
        if point.samples <= last_samples:
            raise ValueError(f"Response counter did not advance for seed {seed}, arm {arm}, update {step}")
        last_samples = point.samples
        x.append(point.samples if by_samples else step)
        pass1.append(point.pass1)
        pass8.append(point.pass8)
    return x, pass1, pass8


def plot_curves(output, seeds, curves, *, by_samples=False, combined=None, show_fresh=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, NullLocator, PercentFormatter

    available = sorted({seed for seed, _, _ in curves})
    pending = [str(s) for s in seeds if s not in available]
    rows = available or [None]
    show_fresh = show_fresh or any(arm == fresh.SERIES for _, arm, _ in curves)
    extra_height = .34 if show_fresh else 0
    height = 2.15 * len(rows) + 2.58 + extra_height
    fig, axes = plt.subplots(len(rows), 2, sharex=True, sharey="col", squeeze=False,
                             figsize=(10.7, height))
    fig.subplots_adjust(left=.108, right=.975, bottom=1.10/height, top=1-(1.75 + extra_height)/height,
                        hspace=.26, wspace=.24)
    ink = "#19323D"
    title = "Sorting validation by " + ("training samples" if by_samples else "training update")
    fig.text(.045, 1-.15/height, title, fontsize=20, fontweight="bold", color=ink, va="top")
    fig.text(.046, 1-.54/height, "128 validation puzzles per checkpoint. Each row follows one training seed.",
             fontsize=10.8, color="#4C6069", va="top")
    handles = [Line2D([], [], **STYLES[a], lw=1.6, label="Count" if a == "C" else a) for a in ARMS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.038, 1-.72/height),
               frameon=False, ncol=6, handlelength=2.4, columnspacing=1.7)
    if show_fresh:
        pending_control = not any(arm == fresh.SERIES for _, arm, _ in curves)
        status = "  ·  awaiting validation" if pending_control else ""
        label = f"Fresh 1e-6  ·  {fresh.LABEL}  ·  seeds 201–203{status}"
        handle = Line2D([], [], **STYLES[fresh.SERIES], lw=1.65, label=label)
        fig.legend(handles=[handle], loc="upper left", bbox_to_anchor=(.038, 1-1.03/height),
                   frameon=False, handlelength=2.4)
    refs = [("96.10% · uniform guessing", "#3B4D54", (0, (3, 3))),
            ("64.59% · even mix of two answer classes, numbers ignored", "#687880", (0, (7, 3)))]
    fig.legend(handles=[Line2D([], [], color=c, ls=dash, label=label) for label,c,dash in refs],
               loc="upper left", bbox_to_anchor=(.038, 1-(1.03+extra_height)/height),
               ncol=2, frameon=False, fontsize=9.5, handlelength=3)
    axes[0, 0].set_title("pass@1   ·   selection metric", loc="left", color=ink, fontsize=12)
    axes[0, 1].set_title("pass@8   ·   at least one solve in eight draws", loc="left", color=ink, fontsize=12)

    for i, seed in enumerate(rows):
        for ax, ref in zip(axes[i], (1/3, 1-(2/3)**8), strict=True):
            ax.grid(axis="y", color="#DBE2E4", lw=.65)
            ax.axhline(ref, color="#3B4D54", lw=1, ls=(0, (3, 3)))
            ax.spines[["top", "right"]].set_visible(False)
            for edge in ("bottom", "left"):
                ax.spines[edge].set_color("#C0CBCE")
            ax.tick_params(labelsize=9, color="#A9B9BD", labelcolor="#394D57")
        # The fixed panel has 43 median-B and 40 median-C puzzles out of 128.
        axes[i, 1].axhline((43 + 40) / 128 * (1 - .5**8), color=refs[1][1],
                           ls=refs[1][2], lw=1.1, zorder=1)
        endpoints = sum((seed, arm, 64) in curves for arm in ARMS)
        axes[i, 0].set_ylabel(f"Seed {seed}\n{endpoints}/6 at 64" if seed else "Validation",
                              color=ink, fontweight="bold")
        arms = (*ARMS, fresh.SERIES) if show_fresh and seed in fresh.SEEDS else ARMS
        for arm in arms:
            x, p1, p8 = learning_curve(curves, seed, arm, by_samples)
            for ax, values in zip(axes[i], (p1, p8), strict=True):
                ax.plot(x, values, **STYLES[arm], lw=1.65, markeredgewidth=1.05)
    singles = [1/3, *(p.pass1 for p in curves.values())]
    lo, hi = min(singles), max(singles)
    margin = max(.007, (hi-lo)*.12)
    axes[0, 0].set_ylim(max(0, lo-margin), min(1, hi+margin))
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    axes[0, 1].set_ylim(0, 1.025)
    axes[0, 1].set_yticks([0, .25, .5, .75, 1])
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    if by_samples:
        # Include the untrained checkpoint while keeping the first 16k responses legible.
        ax = axes[-1, 0]
        ax.set_xscale("symlog", base=2, linthresh=4096, linscale=.5)
        xmax = max([4096, *(p.samples for p in curves.values())])
        ticks = [0]
        tick = 4096
        while tick <= xmax:
            ticks.append(tick)
            tick *= 2
        ax.set_xticks(ticks, [f"{n:,}" for n in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(-200, xmax*1.055)
        xlabel = "Cumulative generated training responses"
        note = "Samples include candidates and training probes. After 4,096, each x-axis tick doubles the sample count."
        stem = "sorting-validation-by-samples"
    else:
        axes[-1, 0].set_xticks(MAIN_STEPS)
        axes[-1, 0].set_xlim(-1.7, 65.7)
        xlabel = "Optimizer updates"
        note = "Markers indicate saved validation checkpoints at updates 0, 16, 32, 48 and 64."
        stem = "sorting-validation"
    for ax in axes[-1]:
        ax.set_xlabel(xlabel, labelpad=6)
    fig.text(.046, .47/height, note, fontsize=9.8, color=ink)
    coverage = " Awaiting first export for seeds " + ", ".join(pending) + "." if pending else ""
    fig.text(.046, .22/height, "Uniform guessing gives 33.33% pass@1 and 96.10% pass@8. The two-class reference mixes B and C equally." + coverage,
             fontsize=9.3, color="#4C6069")
    fig.savefig(output / (stem + ".png"), dpi=165)
    fig.savefig(output / (stem + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    if combined is not None:
        combined.savefig(fig)
    plt.close(fig)


def write_csv(path, rows, columns):
    with path.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def build(workspace):
    from matplotlib.backends.backend_pdf import PdfPages

    workspace = workspace.resolve(strict=True)
    seeds, curves, diagnostics, identities = collect(workspace)
    if not seeds:
        raise ValueError("No Sorting main seeds in the current selection")
    output = workspace / "analysis/sorting"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        (stage / "readout.md").write_text(endpoint_table(seeds, curves))
        write_csv(stage / "per-label.csv", diagnostics, [
            "job", "seed", "arm", "learning_rate", "update", "median_A_mean_p", "median_B_mean_p", "median_C_mean_p",
            "median_abc_sum_minus_100_pp", "median_A_n", "median_B_n", "median_C_n", "validation_export"])
        write_csv(stage / "count-median-c.csv", identities, [
            "seed", "arm", "update", "above_90_percent", "median_C", "overlap", "only_high", "only_median_C", "identical"])
        with PdfPages(stage / "sorting-validation-combined.pdf", metadata={"CreationDate": None}) as combined:
            plot_curves(stage, seeds, curves, combined=combined, show_fresh=(workspace / fresh.LOCAL_QUEUE).exists())
            plot_curves(stage, seeds, curves, by_samples=True, combined=combined, show_fresh=(workspace / fresh.LOCAL_QUEUE).exists())
        for source in stage.iterdir():
            target = output / source.name
            if not target.exists() or source.read_bytes() != target.read_bytes():
                os.replace(source, target)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    print(build(parser.parse_args().workspace))
