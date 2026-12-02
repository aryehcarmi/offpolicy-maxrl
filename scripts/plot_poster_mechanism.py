"""Render one poster panel from its committed mechanism summary, using no raw samples."""

import argparse
import json
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


ROOT = Path(__file__).resolve().parents[1]
INK = "#172A39"
MUTED = "#435964"
GRID = "#DBE3E6"
COLUMNS = {"column1": "No drift", "column2": "Induced drift"}
ROWS = {"batch_error_unscaled": "Raw batch error",
        "batch_error_scaled": "Batch error after one fitted scale per method"}
LABELS = {"count": "Count", "snis": "SNIS = Uncorrected",
          "assigned": "Count × estimated\nmultiplier", "shuffled": "Shuffled multipliers",
          "difficulty": "Difficulty only", "known_t": "Known t (benchmark)"}
COLORS = {"count": "#2B67A0", "snis": "#AB486B", "assigned": "#006963",
          "shuffled": "#697B86", "difficulty": "#98611E", "known_t": "#607681"}


def read_summary(panel):
    path = f"results/mechanism/{panel}/summary.json"
    data = json.loads(subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT))
    if data["panel"] != panel or set(data["columns"]) != set(COLUMNS):
        raise ValueError(f"Unexpected panel or columns in {path}")
    for key, column in data["columns"].items():
        if column["panel"] != panel or column["puzzles"] != 32:
            raise ValueError(f"Unexpected panel metadata for {key}")
        methods = column["methods"]
        if ("known_t" in methods) != (key == "column2"):
            raise ValueError(f"Unexpected benchmark for {key}")
        for measure in ROWS:
            if methods["snis"][measure] != methods["uncorrected"][measure]:
                raise ValueError(f"SNIS and Uncorrected differ for {key} {measure}")
            if key == "column1" and methods["count"][measure] != methods["snis"][measure]:
                raise ValueError(f"No-drift Count differs from SNIS for {measure}")
    return data


def draw_bars(axis, column, key, measure):
    if key == "column1":
        # Center the combined bar between the two rows it represents in the right panel.
        rows = [("count", 0.5), ("assigned", 2), ("shuffled", 3), ("difficulty", 4)]
    else:
        rows = list(zip(LABELS, range(len(LABELS)), strict=True))

    positions, labels = [], []
    for method, pos in rows:
        cell = column["methods"][method][measure]
        estimate, (low, high) = cell["estimate"], cell["ci95"]
        combined = key == "column1" and method == "count"
        ink = "#314D5B" if combined else COLORS[method]
        benchmark = method == "known_t"
        axis.barh(pos, estimate, height=0.52, color="#FFFFFF" if benchmark else ink,
                  edgecolor=ink, linewidth=0.8, hatch="////" if benchmark else None, zorder=2)
        axis.hlines(pos, low, high, color=INK, lw=1.5, zorder=3)
        axis.plot([low, high], [pos, pos], "|", markersize=8, color=INK, markeredgewidth=1.35,
                  zorder=3)
        axis.plot(estimate, pos, "o", ms=4.7, mfc="white", mec=INK, mew=1.0, zorder=4)
        labels.append("Count = SNIS\n= Uncorrected" if combined else LABELS[method])
        positions.append(pos)

    axis.set_yticks(positions, labels, fontsize=11.2, color=INK)
    axis.set_ylim(5.64, -0.64)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, lw=0.9)
    axis.tick_params(axis="y", length=0, pad=8)
    axis.tick_params(axis="x", length=0, pad=5, labelsize=10, colors=MUTED)
    for side, spine in axis.spines.items():
        spine.set_visible(side == "bottom")
    axis.spines["bottom"].set_color("#BBC8CB")


def render(panel):
    summary = read_summary(panel)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.5))
    fig.subplots_adjust(left=0.165, right=0.97, top=0.764, bottom=0.095, hspace=0.44, wspace=0.58)
    fig.text(0.048, 0.953, "Gradient batch error with and without drift",
             fontsize=27, weight="bold", va="center")
    subtitle = ("Discovery panel, 32 puzzles, untrained model, final-RMSNorm gradients."
                if panel == "discovery" else "Confirmation panel, 32 puzzles, scales frozen from discovery.")
    fig.text(0.049, 0.904, subtitle, fontsize=15, color=MUTED, va="center")
    for j, name in enumerate(COLUMNS.values()):
        bounds = axes[0, j].get_position()
        fig.text(bounds.x0 + bounds.width / 2, 0.846, name, ha="center", va="center",
                 fontsize=18.5, weight="bold")
    for i, (measure, title) in enumerate(ROWS.items()):
        endpoint = max(max(cell[measure]["ci95"][1], cell[measure]["estimate"])
                       for column in summary["columns"].values() for cell in column["methods"].values())
        locator = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
        ticks = locator.tick_values(0, endpoint)
        fig.text(0.049, axes[i, 0].get_position().y1 + 0.022, title, fontsize=16.5,
                 weight="bold", va="center")
        for j, key in enumerate(COLUMNS):
            axis = axes[i, j]
            draw_bars(axis, summary["columns"][key], key, measure)
            axis.set_xlim(0, ticks[-1])
            axis.set_xticks(ticks)
            axis.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    fig.text(0.049, 0.032, "Bars show mean squared batch error. Whiskers show 95% bootstrap intervals.",
             fontsize=12.5, color=MUTED)
    directory = ROOT / "results" / "poster"
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        kwargs = {"dpi": 300} if ext == "png" else {"metadata": {"CreationDate": None,
                                                                  "ModDate": None}}
        fig.savefig(directory / f"mechanism-{panel}.{ext}", **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("discovery", "confirmation"))
    render(parser.parse_args().panel)
