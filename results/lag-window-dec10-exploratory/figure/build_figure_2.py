"""Render Figure 2 using Number Sorting validation curves and frozen held-out test results.

Run this script to write figure-2.pdf beside it. A verified build used Python 3.12.3,
Matplotlib 3.10.7, NumPy 2.2.6, fontTools 4.68.0, FreeType 2.6.1, and Tectonic
0.17.0 with a cached LaTeX bundle. Fonts are Arial, DejaVu Sans, and Times New Roman.
"""
import argparse
import csv
import os
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np


# Timestamp of the paper's source PDF (2026-12-10 20:52:41 UTC); Tectonic uses
# it for the creation date and document ID, making repeat exports byte-identical.
FIGURE_SOURCE_DATE_EPOCH = "1796935961"
HERE = Path(__file__).resolve().parent
FROZEN_RELEASE = HERE.parents[1] / "lag-window"
FROZEN_CURVES = FROZEN_RELEASE / "validation-curves.csv"
SORTING_CURVES = HERE.parent / "report" / "sorting-validation-by-update.csv"
SORT_SEEDS = (201, 202, 203, 204, 205)
COUNTDOWN_SEEDS = (101, 102, 103, 104, 105)
SORT_STEPS = (0, 16, 32, 48, 64)
# Native marker fills and outlines in the overview PDF and figsrc/figstyle.py.
COLORS = {"Fresh": "#191919", "Multiplier": "#6A4CE2", "SNIS": "#F47230", "Count": "#257DE0"}
MARKERS = {"Fresh": "o", "Multiplier": "*", "SNIS": "D", "Count": "s"}
OUTLINE = "#15111F"
SM, MD, LG = 6.6, 7.3, 8.4
W, H = 238.65648, 255  # Paper column width and figure height, in PDF points.


def collect(rows, key, metric, factor):
    result = {}
    for row in rows:
        index = key(row)
        if index in result:
            raise ValueError(f"Repeated validation observation: {index}")
        result[index] = factor * float(row[metric])
    return result


def matrix(values, prefix, seeds, steps):
    """Rows are paired training seeds and columns are measured validation checkpoints."""
    return np.asarray([[values[(*prefix, seed, step)] for step in steps] for seed in seeds])


def load_data(frozen_curves, sorting_curves):
    with frozen_curves.open(newline="") as source:
        frozen = collect(csv.DictReader(source),
                         lambda row: (row["task"], row["arm"], int(row["seed"]), int(row["update"])),
                         "validation_pass8", 100)
    with sorting_curves.open(newline="") as text:
        rows = [r for r in csv.DictReader(text) if r["candidate_set"] == "periodic"
                and r["cohort"] == "added Dec 10, exploratory"
                and float(r["rate"]) == 1e-4 and int(r["refresh"]) == 16
                and r["arm"] in {"C", "SNIS", "Oracle-own"}]
    periodic = collect(rows, lambda r: (r["arm"], int(r["seed"]), int(r["update"])),
                       "pass8_percent", 1)
    if len(periodic) != 3 * len(SORT_SEEDS) * len(SORT_STEPS):
        raise ValueError("Incomplete periodic five-seed validation series")
    return frozen, periodic


TABLE_LAYOUT = r"""\documentclass[border=0pt]{standalone}
\usepackage{booktabs,graphicx,fontspec}
\setmainfont{Times New Roman}
\begin{document}
\setlength{\unitlength}{1bp}%
\begin{picture}(PLOT_WIDTH,PLOT_HEIGHT)
  \put(0,0){\includegraphics[width=PLOT_WIDTHbp]{curves.pdf}}
  \put(2,74){\makebox(0,0)[lt]{%
    \begin{minipage}[t]{\dimexpr PLOT_WIDTHbp-4bp\relax}
      \fontsize{7.7bp}{10bp}\selectfont
      \setlength{\tabcolsep}{1.7bp}
      \setlength{\abovetopsep}{0pt}
      \setlength{\heavyrulewidth}{0.65bp}
      \setlength{\lightrulewidth}{0.4bp}
      \renewcommand{\arraystretch}{1.26}
      \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
        \toprule
        & \multicolumn{2}{c}{Test pass@8 (\%)} &
            \multicolumn{2}{c@{}}{Matched − shuffled (pp)} \\
        \cmidrule(lr){2-3}\cmidrule(l){4-5}
        Task & Matched & Shuffled & Mean & 95\% CI \\
        \midrule
        %TABLE_ROWS%
        \bottomrule
      \end{tabular*}
    \end{minipage}%
  }}
\end{picture}
\end{document}
"""

INK, MUTED = "#202328", "#535962"


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def held_out_rows(test_endpoints, test_comparisons):
    endpoints = read_rows(test_endpoints)
    contrasts = read_rows(test_comparisons)
    for task, own_arm, shuffled_arm, seeds, update in [
        ("sorting", "Oracle-match", "Oracle-shuffle", SORT_SEEDS, 64),
        ("countdown", "M-match", "S-match", COUNTDOWN_SEEDS, 32),
    ]:
        scores = []
        for arm in (own_arm, shuffled_arm):
            rows = [r for r in endpoints if r["task"] == task and r["arm"] == arm]
            rows.sort(key=lambda r: int(r["seed"]))
            assert [int(r["seed"]) for r in rows] == list(seeds)
            assert all(int(r["update"]) == update for r in rows)
            scores.append(100 * np.array([float(r["test_pass8"]) for r in rows]))
        contrast, = (r for r in contrasts if (r["task"], r["left"], r["right"], r["metric"])
                     == (task, own_arm, shuffled_arm, "pass@8"))
        paired = scores[0] - scores[1]
        assert np.allclose(paired, np.fromstring(contrast["per_seed_differences_pp"], sep=" "))
        yield (scores[0].mean(), scores[1].mean(), paired.mean(),
               float(contrast["seed_t95_low_pp"]), float(contrast["seed_t95_high_pp"]))


def build(frozen_curves, sorting_curves, test_endpoints, test_comparisons, output):
    frozen, periodic = load_data(frozen_curves, sorting_curves)
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": SM, "pdf.fonttype": 42,
        "axes.labelsize": MD, "axes.edgecolor": "#b5bbc0", "axes.linewidth": .55,
        "axes.spines.right": False, "axes.spines.top": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
    })
    fig = plt.figure(figsize=(W/72, H/72), dpi=160)

    def text(x, y, words, size=SM, color=INK, **kwargs):
        return fig.text(x/W, y/H, words, fontsize=size, color=color, va="center", **kwargs)

    def line(xs, ys, color, width):
        fig.add_artist(Line2D(np.asarray(xs)/W, np.asarray(ys)/H, transform=fig.transFigure,
                              color=color, linewidth=width, solid_capstyle="round"))

    def rate_marker(x, y, rule, hollow):
        color = COLORS[rule]
        fig.add_artist(Line2D([x/W], [y/H], transform=fig.transFigure, linestyle="none",
                              marker=MARKERS[rule],
                              markersize=6.2 if rule == "Multiplier" else 4.1,
                              markerfacecolor="white" if hollow else color,
                              markeredgecolor=color if hollow else OUTLINE,
                              markeredgewidth=.85 if hollow else .5, zorder=6))

    def heading(y, letter, words):
        text(2, y-4.6, letter, LG, weight="bold")
        fig.text(16/W, y/H, words, fontsize=LG, va="top", color=INK,
                 weight="bold", linespacing=1.06)

    heading(253, "(a)", "Sorting: Count collapses at both rates;\nSNIS and the multiplier do not")
    heading(89, "(b)", "Matched vs. shuffled multipliers on held-out puzzles")
    legend_y = 226
    text(27, legend_y, "Learning rate:", weight="bold")
    for x, hollow, rate in [(77, True, "10⁻⁶"), (106, False, "10⁻⁴")]:
        fig.add_artist(Line2D([x/W], [legend_y/H], transform=fig.transFigure, linestyle="none",
                              marker="o", markersize=4.1, markeredgewidth=.8,
                              markeredgecolor="#767676", markerfacecolor="white" if hollow else "#767676"))
        text(x + 5, legend_y, rate, color=MUTED)

    ax = fig.add_axes([27/W, 121/H, 143/W, 97/H])
    ax.set(xlim=(-.5, 65), ylim=(26, 101), xticks=SORT_STEPS,
           yticks=(30, 40, 50, 60, 70, 80, 90, 100))
    ax.set_xlabel("Training updates", labelpad=3.1)
    ax.set_ylabel("Validation pass@8 (%)", labelpad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.4, color="#e7e9eb")
    ax.tick_params(width=.55, length=2, pad=2.7)
    ax.tick_params(axis="y", length=0)

    # The last number spreads the labels vertically. The pointers begin at the
    # measured update-64 means, including the nearly coincident low-rate pair.
    arms = [
        ("Fresh", "Fresh-1e-6", "low", 65.5), ("Multiplier", "Oracle-match", "low", 58.5),
        ("SNIS", "SNIS", "low", 51.5), ("Count", "C", "low", 36.4),
        ("Fresh", "Fresh", "high", 87.5), ("Multiplier", "Oracle-own", "high", 80.5),
        ("SNIS", "SNIS", "high", 73.5), ("Count", "C", "high", 29.4),
    ]
    for rule, arm, rate, label_level in arms:
        low = rate == "low"
        seeds = SORT_SEEDS[:3] if arm == "Fresh-1e-6" else SORT_SEEDS
        if low or rule == "Fresh":
            values = matrix(frozen, ("sorting", arm), seeds, SORT_STEPS)
        else:
            values = matrix(periodic, (arm,), seeds, SORT_STEPS)
        color = COLORS[rule]
        for values_one_seed in values:
            ax.plot(SORT_STEPS, values_one_seed, color=color, lw=.42, alpha=.22, zorder=1)
        mean = values.mean(axis=0)
        ax.plot(SORT_STEPS, mean, color=color, lw=1.45,
                solid_capstyle="round", solid_joinstyle="round", zorder=3)
        to_figure = ax.transData + fig.transFigure.inverted()
        x, y = to_figure.transform((64, mean[-1])) * [W, H]
        label_y = to_figure.transform((64, label_level))[1] * H
        mark_x = x + 15
        line([x, mark_x], [y, label_y], color, .65)
        rate_marker(mark_x, label_y, rule, hollow=low)
        text(mark_x + 5, label_y, "Multiplier (ours)" if rule == "Multiplier" else rule)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [(t.get_text(), t.get_window_extent(renderer)) for t in fig.findobj(Text)
              if t.get_visible() and t.get_text().strip()]
    for i, (s, box) in enumerate(labels):
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), s
        for other, otherbox in labels[i+1:]:
            assert not box.overlaps(otherbox), (s, other)
    table_rows = []
    for task, (own, shuffled, gain, lo, hi) in zip(
        ("Number Sorting", "Countdown"), held_out_rows(test_endpoints, test_comparisons), strict=True,
    ):
        comparison = f"{gain:+.1f} & [{lo:.1f}, {hi:.1f}]".replace("-", "−")
        table_rows.append(f"{task} & {own:.1f} & {shuffled:.1f} & {comparison}")
    layout = TABLE_LAYOUT
    layout = layout.replace("PLOT_WIDTH", str(W)).replace("PLOT_HEIGHT", str(H))
    layout = layout.replace("%TABLE_ROWS%", " \\\\\n".join(table_rows) + r" \\")
    with tempfile.TemporaryDirectory(prefix="figure2-typeset-") as staging:
        stage = Path(staging)
        fig.savefig(stage / "curves.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        (stage / "figure-2.tex").write_text(layout)
        result = subprocess.run(["tectonic", "--only-cached", "figure-2.tex"], cwd=stage,
                                env={**os.environ, "SOURCE_DATE_EPOCH": FIGURE_SOURCE_DATE_EPOCH},
                                capture_output=True, text=True)
        if result.returncode or "Overfull" in result.stderr:
            raise RuntimeError(result.stdout + result.stderr)
        output.write_bytes((stage / "figure-2.pdf").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-curves", type=Path, default=FROZEN_CURVES)
    parser.add_argument("--sorting-curves", type=Path, default=SORTING_CURVES)
    parser.add_argument("--test-endpoints", type=Path, default=FROZEN_RELEASE / "test-endpoints.csv")
    parser.add_argument("--test-comparisons", type=Path, default=FROZEN_RELEASE / "paired-test-comparisons.csv")
    parser.add_argument("--output", type=Path, default=HERE / "figure-2.pdf")
    options = parser.parse_args()
    build(options.frozen_curves, options.sorting_curves, options.test_endpoints,
          options.test_comparisons, options.output)
