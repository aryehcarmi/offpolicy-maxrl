"""Plot tuning scores and observed exploratory training progress on separate PDF pages."""

import csv
import math
from collections import defaultdict
from datetime import datetime
from statistics import fmean
from zoneinfo import ZoneInfo

from matplotlib.ticker import MaxNLocator, PercentFormatter

from maxrl.lag_analysis import METHOD_STYLES, plot
from maxrl.lag_sort import choose_rate
from scripts.lag_sort_readout import read
from scripts.lag_tuning_grid import EXPLORATORY_LABEL, LABEL, METHODS, RATES, UPDATES, exploratory_points


STYLE = {method: METHOD_STYLES["C" if method == "Count" else method][:2] for method in METHODS}
CAPPED_COLOR, CAPPED_MARKER, _ = METHOD_STYLES["Capped Count"]
CAPPED_RATES = (3e-6, 9e-6)
INK = "#19323d"
MUTED = "#4c6069"


def score_axis(ax, title, rates, decimals):
    ax.set_title(title, loc="left", fontsize=13, weight="bold", color=INK, pad=10)
    ax.set_xscale("log")
    ax.set_xticks(rates, [f"{r:.1e}".replace(".0e", "e") for r in rates])
    ax.minorticks_off()
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Mean validation pass@1")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=decimals))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def style_axes(axes):
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bfcbd0")
        ax.grid(axis="y", lw=.65, color="#dbe2e4")
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10, color="#a6b4ba", labelcolor=INK)


def score_line(ax, method, rates, scores):
    color, marker = STYLE[method]
    ax.plot(rates, scores, color=color, marker=marker, ms=6, lw=1.7, label=method)


def sweep_page(pdf, workspace, diagnostics, capped_runs):
    plt = plot()
    fig, (countdown, sorting) = plt.subplots(2, 1, figsize=(10.7, 9.2))
    fig.subplots_adjust(left=.105, right=.94, bottom=.135, top=.79, hspace=.67)
    fig.text(.058, .969, "Learning-rate sweeps", fontsize=22, weight="bold", color=INK, va="top")
    fig.text(.06, .92, f"{LABEL}  ·  Seed 17 in both tasks", fontsize=11, color=MUTED)
    analysis = workspace / "analysis"
    with (analysis / "learning-rate-grid/grid.csv").open(newline="") as f:
        grid = list(csv.DictReader(f))
    if len(grid) != len(METHODS) * len(RATES) or any(int(row["seed"]) != 17 for row in grid):
        raise ValueError("Expected the complete Countdown seed-17 tuning grid")
    for method in METHODS:
        subset = sorted((row for row in grid if row["method"] == method),
                        key=lambda row: float(row["learning_rate"]))
        rates = [float(row["learning_rate"]) for row in subset]
        scores = [fmean(float(row[f"pass1_step_{s}"]) for s in UPDATES) for row in subset]
        if tuple(rates) != RATES or any(not math.isclose(score, float(row["mean_validation_pass1"]))
                                        for row, score in zip(subset, scores, strict=True)):
            raise ValueError(f"Invalid tuning scores for {method}")
        score_line(countdown, method, rates, scores)
    score_axis(countdown, "Countdown   ·   November grid   ·   mean over updates 64, 80 and 96", RATES, 0)
    for run in capped_runs:
        scores = run["validation"]
        if all(str(s) in scores for s in UPDATES):
            countdown.scatter(run["lr"], fmean(scores[str(s)] for s in UPDATES),
                              color=CAPPED_COLOR, marker=CAPPED_MARKER, s=100,
                              label=f"Capped Count {run['lr']:g} · {EXPLORATORY_LABEL}", zorder=5)
    plain = exploratory_points(read(analysis / "exploratory-count/summary.json"))
    for rate, _, status, score in plain:
        if score is not None:
            countdown.scatter(rate, score, edgecolors=STYLE["Count"][0], facecolors="none",
                              marker=STYLE["Count"][1], s=95,
                              label=f"Count {rate:g} · {EXPLORATORY_LABEL}", zorder=5)
    handles, labels = countdown.get_legend_handles_labels()
    fig.legend(handles[:len(METHODS)], labels[:len(METHODS)], loc="upper left",
               bbox_to_anchor=(.052, .906), ncol=4, frameon=False)
    if len(handles) > len(METHODS):
        fig.legend(handles[len(METHODS):], labels[len(METHODS):], loc="upper left",
                   bbox_to_anchor=(.052, .873), ncol=2, frameon=False, fontsize=9)
    curves = defaultdict(lambda: defaultdict(dict))
    for row in diagnostics:
        if row["seed"] == 17 and row["update"] in (16, 24, 32):
            method = "Count" if row["arm"] == "C" else row["arm"]
            doc = read(workspace / row["validation_export"])
            curves[method][float(row["learning_rate"])][row["update"]] = doc["pass1"]
    for method in ("Fresh", "Count", "SNIS"):
        by_rate = curves[method]
        best = choose_rate(by_rate)
        rates = sorted(by_rate)
        scores = [fmean(by_rate[r].values()) for r in rates]
        score_line(sorting, method, rates, scores)
        sorting.scatter(best, scores[rates.index(best)], s=140, facecolors="none",
                        edgecolors=STYLE[method][0], linewidths=1, zorder=5)
    score_axis(sorting, "Sorting   ·   December grid   ·   mean over updates 16, 24 and 32", rates, 1)
    style_axes((countdown, sorting))
    fig.text(.06, .056, "Rings mark the selected sorting rates. The frozen Countdown Count comparison uses 1e-6.",
             fontsize=10, color=MUTED)
    unscored = [f"{rate:g} ({status})" for rate, _, status, score in plain if score is None]
    if unscored:
        fig.text(.06, .031, f"Plain Count, {EXPLORATORY_LABEL}. No tuning score for " + ", ".join(unscored) + ".",
                 fontsize=9.6, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def progress_page(pdf, runs):
    plt = plot()
    fig, axes = plt.subplots(3, 1, figsize=(10.7, 10.4))
    fig.subplots_adjust(left=.115, right=.945, bottom=.12, top=.82, hspace=.63)
    fig.text(.058, .971, "Countdown   ·   capped Count progress", fontsize=22, weight="bold", color=INK, va="top")
    times = [datetime.fromisoformat(r["worker_updated_at"]) for r in runs if r.get("worker_updated_at")]
    when = f"  ·  observed {max(times).astimezone(ZoneInfo('America/New_York')):%b %d, %I:%M %p %Z}" if times else ""
    fig.text(.06, .923, f"Seed 17  ·  {EXPLORATORY_LABEL}{when}",
             fontsize=11, color=MUTED)
    for run, line, offset in zip(runs, ("-", "--"), (0, 2), strict=True):
        updates = run["updates"]
        style = dict(color=CAPPED_COLOR, marker=CAPPED_MARKER, ms=5, ls=line, lw=1.5)
        label = f"{run['lr']:g}   ·   {len(updates)}/96 updates"
        validation = sorted((int(k), v) for k, v in run["validation"].items())
        axes[0].plot([k for k, _ in validation], [v for _, v in validation], label=label, **style)
        steps = [u["update"] for u in updates]
        axes[1].plot(steps, [u["realized_step_length"] for u in updates], markevery=(offset,4), **style)
        axes[2].plot(steps, [u["raw_max"] for u in updates], markevery=(offset,4), **style)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.052, .912),
               frameon=False, ncol=2, columnspacing=2.6)
    axes[0].set_title("Saved validation checkpoints", loc="left", fontsize=13, weight="bold", color=INK)
    axes[0].set_ylabel("Validation pass@1")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    axes[0].set_xticks(range(0, 97, 16))
    axes[0].set_xlim(-2, 98)
    high = max((v for r in runs for v in r["validation"].values()), default=0)
    axes[0].set_ylim(0, min(1, max(.15, high * 1.15)))
    if all(set(r["validation"]) == {"0"} for r in runs) and runs[0]["validation"] == runs[1]["validation"]:
        baseline = runs[0]["validation"]["0"]
        axes[0].annotate(f"{baseline:.2%} at baseline for both rates", (0, baseline),
                         xytext=(10, 7), textcoords="offset points", fontsize=10, color=MUTED)
    axes[0].set_xlabel("Optimizer update")
    axes[1].set_title("Measured parameter displacement per update", loc="left", fontsize=13, weight="bold", color=INK)
    axes[1].set_ylabel("Realized L2 step length")
    axes[1].set_ylim(bottom=0)
    axes[2].set_title("Largest raw importance weight among successful responses", loc="left",
                      fontsize=13, weight="bold", color=INK)
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Raw weight (log scale)")
    axes[2].axhline(2, color=MUTED, lw=1.1, ls="--")
    for ax in axes[1:]:
        ax.set_xlabel("Optimizer update")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
    style_axes(axes)
    fig.text(.06, .053, "Validation is saved every 16 updates. The tuning score uses updates 64, 80 and 96.",
             color=MUTED, fontsize=10)
    fig.text(.06, .029, "The horizontal dashed line marks the applied weight cap of 2. Each point uses measurements from its own update.",
             color=MUTED, fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)


def append_sweeps(pdf, workspace, diagnostics):
    snapshot = read(workspace / "analysis/exploratory-count-cap/summary.json")
    runs = sorted(snapshot["runs"].values(), key=lambda r: r["lr"])
    if (snapshot["label"] != EXPLORATORY_LABEL or tuple(r["lr"] for r in runs) != CAPPED_RATES
            or any((r["method"], r["seed"], r["cap"]) != ("count_cap", 17, 2) for r in runs)):
        raise ValueError("Unexpected capped Count run identity")
    sweep_page(pdf, workspace, diagnostics, runs)
    progress_page(pdf, runs)
