"""Build this week's validation and training chart packet from saved records."""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from scripts import lag_validation_figures as legacy
from maxrl.lag_analysis import METHOD_STYLES, verify_evaluation
from maxrl.lag_engine import RunManifest

NAME = "validation-countdown-and-sorting.pdf"
INK, GRAY = "#19323d", "#475e68"
SLUGS = ["countdown-updates", "countdown-responses", "sorting-updates", "sorting-responses",
         "learning-rate-sweeps", "capped-count-training", "countdown-efficiency", "twice-used-validation",
         "sorting-median-label", "twice-used-peak-batches", "countdown-multiplier",
         "post-hoc-sampler-age", "tuning-step-lengths", "refresh-once-step-lengths",
         "refresh-once-validation"]


def rows(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def header(fig, title, sub):
    fig.text(.06, .965, title, weight="bold", fontsize=20, color=INK, va="top")
    fig.text(.061, .90, sub, fontsize=10.3, color=GRAY, va="top")


def finish(pdf, fig, lines):
    for i,line in enumerate(lines):
        fig.text(.06, .041 + .030 * (len(lines)-i-1), line, fontsize=9.0, color=GRAY)
    pdf.savefig(fig)
    plt.close(fig)


def axes_style(ax, grid="y"):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#a8b8be")
    ax.tick_params(colors=GRAY, labelsize=9)
    ax.grid(axis=grid, color="#e2e8e9", lw=.7)
    ax.set_axisbelow(True)


def sorting_labels(pdf):
    import json

    arms = ("C", "Fresh", "SNIS", "M-match", "Oracle-match", "Oracle-shuffle")
    seeds = range(201, 206)
    observed = [r for r in rows("A1/endpoint-by-label.csv")
                if r["arm"] in arms and int(r["seed"]) in seeds and r["status"] == "observed"]
    baselines = [r for r in observed if r["update"] == "0"]
    if {r["arm"] for r in baselines} != set(arms):
        raise ValueError("No observed baseline for one or more original sorting arms")

    def panel_key(row):
        doc = json.loads((WORK / row["validation_file"]).read_bytes())
        scores = tuple(sorted((p["puzzle_id"], p["pass1"], p["pass8"]) for p in doc["rows"]))
        if len({puzzle_id for puzzle_id, _, _ in scores}) != 128 or doc["step"] != 0:
            raise ValueError("Invalid baseline validation panel")
        return doc["checkpoint_id"], scores

    shared_baseline = panel_key(baselines[0])
    if any(panel_key(r) != shared_baseline for r in baselines[1:]):
        raise ValueError("Sorting baseline exports disagree on checkpoint, puzzle ID or probability")

    pooled = {r["arm"]: r for r in rows("A1/pooled-by-arm.csv") if r["update"] == "64"}
    fresh = {int(r["seed"]): r for r in observed if r["arm"] == "Fresh" and r["update"] == "64"}
    table = [("Baseline (all arms)", "0", "201–205", baselines[0])]
    for arm in arms:
        record = pooled[arm]
        coverage = record["seeds"].split(",")
        seed_label = "–".join((coverage[0], coverage[-1])) if coverage == [
            str(i) for i in range(int(coverage[0]),int(coverage[-1])+1)
        ] else ", ".join(coverage)
        table.append(("Count" if arm == "C" else arm, "64", seed_label, record))
    for seed in seeds:
        table.append((f"Fresh · seed {seed}", "64", str(seed), fresh.get(seed)))

    fig, ax = plt.subplots(figsize=(11, 8.6))
    fig.subplots_adjust(left=.06, right=.97, bottom=.19, top=.82)
    header(fig, "Sorting validation by median label",
           "Mean exact solve probability within each class. For a policy that ignores the numbers, A + B + C equals 100%.")
    ax.set_xlim(0, 1)
    ax.set_ylim(len(table) + .5, -1.4)
    ax.axis("off")
    numeric_x = (.57, .70, .83, .985)
    # The final column sums three class means. It can exceed 100%.
    ax.fill_betweenx([-1.35, len(table)-.5], .855, 1, color="#edf3f4", zorder=0)
    for x, heading, align in [(.01, "Method", "left"), (.30, "Update", "center"),
                              (.42, "Seeds", "center"), *zip(numeric_x, ("A  (45)", "B  (43)", "C  (40)", "A + B + C"), ["right"]*4)]:
        ax.text(x, -.95, heading, ha=align, va="center", fontsize=11, weight="bold", color=INK)
    ax.hlines(-.45, 0, 1, color="#7c959e", lw=1.2)
    for i, (label, step, coverage, record) in enumerate(table):
        ax.text(.01, i, label, ha="left", va="center", fontsize=11, color=INK)
        ax.text(.30, i, step, ha="center", va="center", fontsize=10.5, color=GRAY)
        ax.text(.42, i, coverage, ha="center", va="center", fontsize=10.5, color=GRAY)
        if record is None:
            values = ["—"] * 4
        else:
            means = [100 * float(record["mean_p_" + median]) for median in "ABC"]
            values = [f"{v:.6f}%" if 0 < v < .01 else f"{v:.2f}%" for v in means]
            values.append(f"{math.fsum(means):.2f}%")
        for j, (x, val) in enumerate(zip(numeric_x, values)):
            ax.text(x, i, val, ha="right", va="center", fontsize=11,
                    weight="semibold" if j == 3 else "normal", color=INK)
        section_end = i in (0, len(arms), len(table)-1)
        ax.hlines(i + .5, 0, 1, color="#9eb2b9" if section_end else "#e3e9ea",
                  lw=1.0 if section_end else .6)
    finish(pdf,fig,[f"The shared baseline matched by checkpoint and puzzle across {len(baselines)} observed exports. Each arm mean weights its seeds equally.",
                    "At update 64, seed 205 was unavailable for M-match, Oracle-match and Oracle-shuffle.",
                    "Fresh rows use the original arm. The exploratory Fresh 1e−6 control had no validation export in this snapshot."])


def peak_batches(pdf):
    data = {(int(r["seed"]),r["batch"],int(r["use"])):r for r in rows("A2/batch-uses.csv")}
    seeds=list(range(101,106)); x=np.arange(5)
    fig, axes=plt.subplots(1,2,figsize=(11,6.2))
    fig.subplots_adjust(left=.09,right=.97,bottom=.26,top=.71,wspace=.28)
    header(fig,"Twice-used Count at the largest step",
           "For each seed, compare the two uses of its peak batch with the immediately following batch.")
    color, marker, _ = METHOD_STYLES["R2"]
    styles=[("peak",1,"Peak batch, first use","none",-.14),
            ("peak",2,"Peak batch, second use","full",0.),
            ("next",1,"Following batch, first use","left",.14)]
    for ax,field,title in zip(axes,["realized_length","success_log_weight_max"],
                             ["Measured parameter displacement","Largest successful importance weight"]):
        for pos,s in enumerate(seeds):
            ys=[float(data[s,k,u][field]) for k,u,*_ in styles]
            if field=="success_log_weight_max": ys=np.array(ys)/np.log(10)
            ax.plot(pos+np.array([-.14,0.,.14]),ys,color="#b1bdc1",lw=.9,zorder=1)
        for k,u,label,fill,off in styles:
            y = np.array([float(data[s,k,u][field]) for s in seeds])
            if field=="success_log_weight_max": y=y/np.log(10)
            ax.plot(x+off,y,color=color,marker=marker,ls="none",label=label,ms=8,
                    fillstyle=fill,markerfacecoloralt="white",zorder=3)
        ax.set_xticks(x,seeds);ax.set_xlabel("Countdown seed")
        ax.set_title(title,loc="left",weight="bold",fontsize=12,color=INK)
        axes_style(ax)
    axes[0].set_yscale("symlog",linthresh=.001,linscale=.55)
    axes[0].set_ylim(-.00018, 3.9)
    axes[0].set_yticks([0,.001,.01,.1,1], ["0",".001",".01",".1","1"])
    axes[0].set_ylabel("Realized L2 step length")
    axes[1].axhline(0,color=GRAY,ls=":",lw=1);axes[1].set_ylabel("log10 of maximum weight")
    ratios = []
    for seed in seeds:
        first = float(data[seed,"peak",1]["success_log_weight_max"])
        second = float(data[seed,"peak",2]["success_log_weight_max"])
        ratios.append(math.exp(second - first))
    axes[1].set_xticks(x,[f"{s}\n{ratio:,.1f}×" for s,ratio in zip(seeds,ratios)])
    axes[1].set_xlabel("Seed and ratio of peak-batch maxima (second use ÷ first use)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.052,.85),frameon=False,ncols=3,fontsize=9)
    n=[int(data[s,"next",1]["success_count"]) for s in seeds]
    finish(pdf,fig,[f"The following batches contained {', '.join(map(str,n[:-1]))} and {n[-1]} verified successes for seeds 101–105, respectively.",
                    "All five took a measured zero-length step on that batch. Seed 103 requested a nonzero displacement of 7.89 × 10⁻¹⁸.",
                    "The left axis uses a linear segment near zero and logarithmic spacing above 0.001."])


def probe_page(pdf):
    paired = rows("A3/paired-validation.csv")
    stats={(r["population"],r["quantity"]):r for r in rows("A3/five-seed-intervals.csv")}
    overall=stats["validation","assigned_minus_shuffled_pp"]
    fig, axes=plt.subplots(1,2,figsize=(11,6.4),gridspec_kw={"width_ratios":[1,1.06]})
    fig.subplots_adjust(left=.12,right=.97,bottom=.22,top=.77,wspace=.45)
    header(fig,"Countdown multiplier and validation",
           "Five final seeds. Left: paired local-update-32 validation. Right: eight-probe split-half covariance.")
    ax=axes[0]; diff=[float(r["difference_pp"]) for r in paired]
    ax.scatter(diff, np.arange(5,0,-1),color=GRAY)
    mean,lo,hi=[float(overall[k]) for k in ("estimate","paired_or_seed_t95_low","paired_or_seed_t95_high")]
    ax.errorbar(mean,0,xerr=[[mean-lo],[hi-mean]],color=INK,marker="D",capsize=5)
    ax.set_yticks(np.arange(5,-1,-1),[r["seed"] for r in paired]+["Mean"]);ax.set_ylim(-.55,5.55)
    ax.set_xlabel("Assigned minus shuffled (percentage points)")
    ax.set_title("Validation pass@1",loc="left",weight="bold",color=INK,fontsize=12)
    ax=axes[1]
    for j,pop in enumerate(["all","K>0"]):
        r=stats[pop,"half_cov_signal"]
        mean,lo,hi=[float(r[k]) for k in ("estimate","paired_or_seed_t95_low","paired_or_seed_t95_high")]
        color, marker, _ = METHOD_STYLES["M-match"]
        ax.errorbar(mean,1-j,xerr=[[mean-lo],[hi-mean]],color=color,marker=marker,
                    markerfacecolor="white" if j else color,capsize=5)
    ax.set_yticks([1,0],["All puzzles","K > 0"]);ax.set_ylim(-.7,1.7)
    ax.set_xlabel("Covariance of log half-multipliers")
    ax.set_title("Within-update repeatability",loc="left",weight="bold",color=INK,fontsize=12)
    for ax in axes:
        axes_style(ax,grid="x");ax.axvline(0,ls="--",color=GRAY,lw=.95)
    finish(pdf,fig,["Whiskers show unadjusted 95% t intervals across seeds. K is the success count among eight stale candidates.",
                    "This covariance estimates variation between puzzles in the expected eight-probe log multiplier within an update."])


def tuning_steps(pdf):
    data=rows("A5/step-length-by-update.csv")
    fig,axs=plt.subplots(3,1,figsize=(10.7,9.8),sharex=True)
    fig.subplots_adjust(left=.12,right=.96,bottom=.15,top=.80,hspace=.4)
    header(fig,"Requested and realized training steps",
           "Countdown tuning seed 17. The capped runs were added Dec 7, exploratory.")
    handles = {}
    for ax,method,rate in zip(axs,["count_cap","count_cap","fresh"],["3e-6","9e-6","1e-6"]):
        sub=[r for r in data if r["method"]==method and r["rate"]==rate]
        if len(sub)!=96:raise ValueError("Tuning step coverage changed")
        x=np.array([int(r["update"]) for r in sub])
        name="Capped Count" if method=="count_cap" else "Fresh"
        curves = [("requested_displacement",name,"requested","-",0),
                  ("reference_requested_displacement","Count","requested","--",3)]
        if method == "count_cap":
            curves.append(("realized_displacement",name,"realized",":",5))
        for field,arm,quantity,line,offset in curves:
            color,marker,_ = METHOD_STYLES["C" if arm == "Count" else arm]
            series=[float(r[field]) if r[field] else math.nan for r in sub]
            label=f"{arm}, {quantity}"
            handle, = ax.plot(x,series,color=color,ls=line,marker=marker,ms=4,markevery=(offset,8),
                              lw=1.3,label=label)
            handles[label]=handle
        ax.set_title(f"{name} and plain Count at {rate}",fontsize=12,color=INK,loc="left",weight="bold")
        ax.set_yscale("symlog",linthresh=1e-5);ax.set_ylabel("L2 step length")
        axes_style(ax)
    axs[-1].set_xticks([1,16,32,48,64,80,96]);axs[-1].set_xlabel("Optimizer update")
    fig.legend(handles=[handles[k] for k in ("Capped Count, requested","Capped Count, realized",
                                            "Count, requested","Fresh, requested")],
               loc="upper left",bbox_to_anchor=(.052,.865),ncols=4,fontsize=9,frameon=False)
    finish(pdf,fig,["November runs saved requested steps. Realized displacements are available only for the two December capped runs.",
                    "Vertical axes use logarithmic spacing above 10⁻⁵ and a linear segment near zero."])


def refresh_pages(pdf):
    seeds = range(101, 106)
    statuses = [json.loads((HERE / f"R1/status/{seed}.json").read_bytes()) for seed in seeds]
    last_seen = max(datetime.fromisoformat(status["observed_at"]) for status in statuses if status.get("observed_at"))
    snapshot = last_seen.astimezone(ZoneInfo("America/New_York")).strftime("%b %-d, %Y · %-I:%M %p %Z")
    arms = ("Count", "Refresh-once")
    styles = {"Count": METHOD_STYLES["C"], "Refresh-once": ("#bd4b19", "o", "--")}
    lengths = {}
    for row in rows("R1/step-lengths.csv"):
        seed, step = int(row["seed"]), int(row["local_update"])
        if seed not in seeds or not 1 <= step <= 32:
            raise ValueError(f"Unexpected Countdown seed or local update: {seed}, {step}")
        for arm, prefix in zip(arms, ("C", "R1")):
            values = [row[f"{prefix}_{kind}_length"] for kind in ("requested", "realized")]
            if not any(values):
                continue
            pair = tuple(float(v) * 1000 for v in values)
            key = seed, arm, step
            if key in lengths or not all(math.isfinite(v) and v >= 0 for v in pair):
                raise ValueError(f"Invalid step lengths for {key}")
            lengths[key] = pair

    checkpoints = (0, 8, 16, 24, 32)
    validation = {}
    for seed in seeds:
        fork = WORK / "jobs" / f"cd-{seed}-Fork"
        parent = json.loads((fork / "validation/000000.json").read_bytes())
        parent_id = json.loads((fork / "complete.json").read_bytes())["checkpoint_id"]
        panel = verify_evaluation(parent)
        if parent["checkpoint_id"] != parent_id or len(panel) != 128:
            raise ValueError(f"Invalid Countdown validation baseline for seed {seed}")
        for arm, code, source in (("Count", "C", WORK), ("Refresh-once", "Refresh-once", HERE / "R1/collected")):
            job = f"cd-{seed}-{code}"
            manifest = RunManifest(**json.loads((WORK / "manifests" / f"{job}.json").read_bytes()))
            if (manifest.task, manifest.arm, manifest.seed) != ("countdown", code, seed):
                raise ValueError(f"Unexpected manifest for {job}")
            for step in checkpoints:
                path = source / "jobs" / job / "validation" / f"{step:06}.json"
                if not path.is_file():
                    continue
                record = json.loads(path.read_bytes())
                points = verify_evaluation(record)
                checkpoint = f"lag-window-v1/{manifest.key}/step-{step:06}" if step else parent_id
                if (record["step"] != step or record["checkpoint_id"] != checkpoint
                        or record["evaluation_responses"] != 1024 or points.keys() != panel.keys()
                        or (step == 0 and points != panel)):
                    raise ValueError(f"Unexpected validation panel or checkpoint in {path}")
                validation[seed, arm, step] = 100 * record["pass1"], 100 * record["pass8"]

    for data, updates, topic, labels, footnote in (
        (lengths, tuple(range(1, 33)), "optimizer step lengths",
         ("Requested L2 length (×10⁻³)", "Realized L2 length (×10⁻³)"),
         "Requested length is the learning rate times the gradient norm. Realized length is the measured parameter displacement."),
        (validation, checkpoints, "validation accuracy", ("Validation pass@1 (%)", "Validation pass@8 (%)"),
         "Each marker uses the same 128 validation puzzles with eight responses per puzzle. Update 0 is the shared Count fork."),
    ):
        complete = all((seed, arm, step) in data for seed in seeds for arm in arms for step in updates)
        if not complete:
            raise ValueError("The released analysis requires all five complete curves.")
        subtitle = "All five seeds have complete curves."
        fig, axes = plt.subplots(2, 5, sharex=True, sharey="row", figsize=(12.4, 7.1))
        fig.subplots_adjust(left=.085, right=.978, bottom=.17, top=.75, hspace=.20, wspace=.14)
        header(fig, f"Refresh-once and Count · {topic}", f"Countdown seeds 101–105. {subtitle}")
        for col, seed in enumerate(seeds):
            available = [step for step in updates if (seed, "Refresh-once", step) in data]
            coverage = f"R1 through {max(available)}"
            axes[0, col].set_title(f"Seed {seed}\n{coverage}", color=INK, fontsize=10.4, pad=6)
            for row in range(2):
                ax = axes[row, col]
                for arm in arms:
                    color, marker, line = styles[arm]
                    series = [data.get((seed, arm, step), (math.nan, math.nan))[row] for step in updates]
                    ax.plot(updates, series, color=color, marker=marker, ms=3.3 if data is lengths else 5,
                            ls=line, lw=1.3, markerfacecolor=color if arm == "Count" else "none",
                            label="Count (C)" if arm == "Count" else "Refresh-once (R1)")
                axes_style(ax)
                if not col:
                    ax.set_ylabel(labels[row], fontsize=10)
                ticks = (1, 8, 16, 24, 32) if data is lengths else checkpoints
                ax.set_xticks(ticks)
                ax.set_xlim(min(updates) - 1, max(updates) + 1)
        if data is lengths:
            for row in axes:
                row[0].set_ylim(bottom=0)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
                   bbox_to_anchor=(.98, .92), frameon=False, ncols=2, fontsize=10)
        fig.text(.978, .967, snapshot, ha="right", va="top", fontsize=9, color=GRAY)
        fig.text(.53, .097, "Local optimizer update since the Count fork at global update 96", ha="center", fontsize=10, color=INK)
        finish(pdf, fig, [footnote])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    curves = legacy.countdown_curves(WORK)
    seeds, sort_curves, diagnostics, _ = legacy.sorting.collect(WORK)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        stage=Path(tmp)
        with PdfPages(stage/"current.pdf",metadata={"CreationDate":None,"ModDate":None}) as pdf:
            for mode in (False,True): legacy.countdown_page(pdf,curves,by_samples=mode)
            for mode in (False,True):
                legacy.sorting.plot_curves(stage,seeds,sort_curves,by_samples=mode,combined=pdf,show_fresh=True)
            legacy.append_sweeps(pdf, WORK, diagnostics)
            legacy.efficiency(WORK,stage/"efficiency",combined=pdf)
            legacy.twice_used_count_page(pdf,WORK)
            sorting_labels(pdf);peak_batches(pdf);probe_page(pdf)
        with PdfPages(stage/"tuning.pdf",metadata={"CreationDate":None,"ModDate":None}) as pdf:
            tuning_steps(pdf)
            refresh_pages(pdf)
        target=stage/NAME
        subprocess.run(["pdfunite",str(stage/"current.pdf"),str(HERE/"A4/post-hoc-sampler-age.pdf"),str(stage/"tuning.pdf"),str(target)],check=True)
        subprocess.run(["pdftoppm","-png","-r","140",str(target),str(stage/"render")],check=True)
        renders=sorted(stage.glob("render-*.png"))
        if len(renders)!=len(SLUGS):raise ValueError("Unexpected page count")
        for i,(render,slug) in enumerate(zip(renders,SLUGS),1):
            os.replace(render,OUT/f"{i:02d}-{slug}.png")
        os.replace(target,OUT/NAME)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="Saved experiment workspace with validation, timing and training records.")
    parser.add_argument("--analysis-inputs", type=Path, help="Directory with the archived A1–A6 and R1 analyses.")
    parser.add_argument("--output", type=Path, default=REPO / "results/lag-window/figures")
    args = parser.parse_args()
    WORK = args.workspace.resolve()
    HERE = args.analysis_inputs or (WORK / "analysis/tuesday-wednesday")
    OUT = args.output
    main()
