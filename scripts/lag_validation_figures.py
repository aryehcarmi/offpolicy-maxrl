"""Build the Countdown and sorting validation report, including the seed-17 sweeps."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from maxrl.lag_analysis import METHOD_STYLES, plot, verify_evaluation
from maxrl.lag_engine import RunManifest
from scripts import lag_sort_readout as sorting
from scripts.lag_count_audit import efficiency, job_files
from scripts.lag_sweep_pages import append_sweeps


ARMS = {"C": "Count", "M-match": "Assigned (M-match)", "S-match": "Shuffled (S-match)"}
STEPS = (0, 8, 16, 24, 32)


def countdown_curves(workspace):
    curves = {}
    for seed in range(101, 106):
        root = workspace / "jobs"
        fork = root / f"cd-{seed}-Fork"
        parent = sorting.read(fork / "validation/000000.json")
        parent_id = sorting.read(fork / "complete.json")["checkpoint_id"]
        if parent["checkpoint_id"] != parent_id:
            raise ValueError(f"Countdown seed {seed} has inconsistent parent validation")
        panel = verify_evaluation(parent)
        for arm in ARMS:
            name = f"cd-{seed}-{arm}"
            manifest = RunManifest(**sorting.read(workspace / "manifests" / (name + ".json")))
            if (manifest.task, manifest.seed, manifest.arm) != ("countdown", seed, arm):
                raise ValueError(f"Unexpected manifest for {name}")
            for step in manifest.validation_steps:
                path = root / name / "validation" / f"{step:06}.json"
                if not path.is_file():
                    continue
                row = sorting.read(path)
                points = verify_evaluation(row)
                checkpoint = f"lag-window-v1/{manifest.key}/step-{step:06}" if step else parent_id
                if (row["step"] != step or row["checkpoint_id"] != checkpoint or len(points) != 128
                        or points.keys() != panel.keys() or row["evaluation_responses"] != 1024):
                    raise ValueError(f"Unexpected Countdown validation panel or checkpoint: {path}")
                if step == 0 and points != panel:
                    raise ValueError(f"Countdown baseline differs from the shared parent: {path}")
                # 32 prompts x 8 candidates; matched arms add 16 old and 16 current probes per prompt.
                samples = row["responses"]
                if samples != step * 32 * (8 if arm == "C" else 40):
                    raise ValueError(f"Unexpected cumulative training response count: {path}")
                curves[seed, arm, step] = (samples, row["pass1"], row["pass8"])
    return curves


def countdown_page(pdf, curves, *, by_samples):
    plt = plot()
    seeds = sorted({seed for seed, _, _ in curves})
    if not seeds:
        raise ValueError("No Countdown validation checkpoints available")
    height = 2.05 * len(seeds) + 2.4
    fig, axes = plt.subplots(len(seeds), 2, sharex=True, sharey="col", squeeze=False,
                             figsize=(10.7, height))
    fig.subplots_adjust(left=.108, right=.975, bottom=1.46 / height, top=1 - 1.4 / height,
                        hspace=.25, wspace=.24)
    ink, muted = "#19323D", "#4C6069"
    title = "Countdown validation by " + ("training samples" if by_samples else "training update")
    fig.text(.045, 1 - .15 / height, title, fontsize=20, fontweight="bold", color=ink, va="top")
    fig.text(.046, 1 - .54 / height, "128 validation puzzles and eight sampled answers per puzzle at each checkpoint.",
             fontsize=10.8, color=muted, va="top")
    handles = []
    for arm, label in ARMS.items():
        color, marker, ls = METHOD_STYLES[arm]
        handles.append(Line2D([], [], color=color, marker=marker, ls=ls, lw=1.65, ms=4.5,
                              markerfacecolor="none" if arm == "M-match" else color, label=label))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.038, 1 - .72 / height),
               frameon=False, ncol=3, handlelength=2.4, columnspacing=1.9)
    for col, label in enumerate(("pass@1  ·  successful answers", "pass@8  ·  puzzles solved at least once")):
        axes[0, col].set_title(label, loc="left", fontsize=12, color=ink)
        axes[0, col].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes[0, col].yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    for axis_row, seed in zip(axes, seeds, strict=True):
        axis_row[0].set_ylabel(f"Seed {seed}", color=ink, fontweight="bold")
        for ax in axis_row:
            ax.grid(axis="y", color="#DBE2E4", lw=.65)
            ax.spines[["top", "right"]].set_visible(False)
            for edge in ("bottom", "left"):
                ax.spines[edge].set_color("#C0CBCE")
            ax.tick_params(labelsize=9, color="#A9B9BD", labelcolor="#394D57")
        for arm in ARMS:
            samples, pass1, pass8 = zip(*(curves.get((seed, arm, step), (math.nan,) * 3) for step in STEPS))
            color, marker, ls = METHOD_STYLES[arm]
            for ax, y in zip(axis_row, (pass1, pass8), strict=True):
                ax.plot(samples if by_samples else STEPS, y, color=color, marker=marker, ls=ls,
                        markerfacecolor="none" if arm == "M-match" else color, lw=1.65, ms=4.5)
    if by_samples:
        ticks = (0, 8192, 20480, 30720, 40960)
        xlabel = "Cumulative training responses per arm since fork"
        notes = ("At update 32, Count uses 8,192 archived candidate responses.",
                 "Each matched arm uses the same candidates plus 16,384 frozen probes and 16,384 current probes (40,960 total).",
                 "Each response counts once within an arm. Totals exclude validation draws and training before the shared fork.")
    else:
        ticks = STEPS
        xlabel = "Optimizer updates since fork"
        notes = ("Local update 0 is the shared Count checkpoint at global update 96. Local update 32 is global update 128.",
                 "Assigned and shuffled apply their own gradient directions at the step lengths recorded for Count.")
    for ax in axes[-1]:
        ax.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
        ax.set_xlabel(xlabel, labelpad=6)
    for i, note in enumerate(notes):
        fig.text(.046, (.69 - .21 * i) / height, note, fontsize=9.3, color=muted)
    pdf.savefig(fig)
    plt.close(fig)


def twice_used_count_page(pdf, workspace):
    plt = plot()
    seeds = range(101, 106)
    fig, axes = plt.subplots(2, len(seeds), sharex=True, sharey="row", figsize=(10.7, 5.8))
    fig.subplots_adjust(left=.083, right=.975, bottom=.19, top=.755, hspace=.22, wspace=.18)
    ink, muted = "#19323D", "#4C6069"
    fig.text(.05, .955, "Countdown validation for twice-used Count (R2)",
             fontsize=20, weight="bold", color=ink, va="top")
    fig.text(.052, .866, "Each seed starts from its Count-96 checkpoint. R2 uses each candidate batch for two updates at learning rate 1e-6.",
             fontsize=10, color=muted)
    for col, seed in enumerate(seeds):
        manifest, job = job_files(workspace, "countdown", seed, "R2")
        parent = sorting.read(workspace / "jobs" / f"cd-{seed}-Fork" / "validation/000000.json")
        panel = verify_evaluation(parent)
        series = {}
        for step in manifest.validation_steps:
            path = job / "validation" / f"{step:06}.json"
            if not path.is_file():
                continue
            row = sorting.read(path)
            points = verify_evaluation(row)
            checkpoint = f"lag-window-v1/{manifest.key}/step-{step:06}" if step else parent["checkpoint_id"]
            if (row["step"] != step or row["checkpoint_id"] != checkpoint or points.keys() != panel.keys()
                    or len(points) != 128 or row["evaluation_responses"] != 1024 or (step == 0 and points != panel)):
                raise ValueError(f"Unexpected R2 validation panel or checkpoint: {path}")
            series[step] = row
        latest = f"through update {max(series)}" if series else "awaiting validation"
        axes[0, col].set_title(f"Seed {seed}\n{latest}", fontsize=10, color=ink)
        for ax, metric in zip(axes[:, col], ("pass1", "pass8"), strict=True):
            color, marker, ls = METHOD_STYLES["R2"]
            ax.plot(manifest.validation_steps, [series.get(s, {}).get(metric, math.nan) for s in manifest.validation_steps],
                    lw=1.65, marker=marker, ms=4.4, color=color, ls=ls)
            ax.set_xticks((0, 32, 64))
            ax.set_xlim(-3, 67)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", color="#DBE2E4", lw=.65)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#B8C5C9")
            ax.tick_params(labelsize=9, color="#A9B9BD", labelcolor=muted)
    for ax, label in zip(axes[:, 0], ("pass@1", "pass@8"), strict=True):
        ax.set_ylabel(label, color=ink, fontweight="bold")
        ax.set_ylim(bottom=-.019)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    fig.text(.53, .102, "Optimizer updates since fork", ha="center", fontsize=11, color=ink)
    fig.text(.052, .043, "Each marker summarizes 128 validation puzzles with eight sampled answers each. Missing exports appear as gaps.",
             fontsize=9.5, color=muted)
    pdf.savefig(fig)
    plt.close(fig)


def build(workspace):
    workspace = workspace.resolve(strict=True)
    curves = countdown_curves(workspace)
    sorting_seeds, sorting_curves, diagnostics, _ = sorting.collect(workspace)
    target = workspace / "analysis/validation-countdown-and-sorting.pdf"
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp)
        staged_pdf = stage / target.name
        with PdfPages(staged_pdf, metadata={"Title": "Countdown and sorting validation",
                                            "CreationDate": None, "ModDate": None}) as pdf:
            for by_samples in (False, True):
                countdown_page(pdf, curves, by_samples=by_samples)
            for by_samples in (False, True):
                sorting.plot_curves(stage, sorting_seeds, sorting_curves, by_samples=by_samples, combined=pdf,
                                    show_fresh=(workspace / sorting.fresh.LOCAL_QUEUE).is_file())
            append_sweeps(pdf, workspace, diagnostics)
            efficiency(workspace, stage / "efficiency", combined=pdf)
            twice_used_count_page(pdf, workspace)
        staged_pdf.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    print(build(parser.parse_args().workspace))
