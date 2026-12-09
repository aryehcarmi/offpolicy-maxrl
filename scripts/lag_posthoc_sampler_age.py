"""Post hoc, validation-only sampler-age summaries from the November frozen matrix."""
import argparse
import csv
import math
import os
import statistics as st
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
METHODS = {"fresh": "Fresh", "uncorrected": "Uncorrected", "count": "Count", "snis": "SNIS"}
# Two-sided t(.975), df = 2 and 4 for the three- and five-seed comparisons.
T = {2: 4.3026527297, 4: 2.7764451052}


def interval(xs):
    avg = st.mean(xs)
    margin = T[len(xs)-1]*st.stdev(xs)/math.sqrt(len(xs))
    return avg,avg-margin,avg+margin


def write(name, rows):
    with (OUT/name).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def csv_out(name, rows):
    write(name,[dict(design="post hoc",**r) for r in rows])


def load():
    final, tune, rates = {}, {}, {}
    with (REPO/"results/matrix/metrics.csv").open() as f:
        for r in csv.DictReader(f):
            if not (r["split"]=="validation" and r["stage"] in {"main","tune"}
                    and r["experiment"]=="controlled_matrix" and r["measurement_status"]=="complete"):
                continue
            arm,seed,step,lr=r["method"],int(r["seed"]),int(r["training_step"]),float(r["learning_rate"])
            v=100*int(r["pass@1_numerator"])/int(r["pass@1_denominator"])
            assert abs(v-100*float(r["pass@1"]))<1e-10
            if r["stage"]=="main":
                assert (arm,seed,step) not in final
                final[arm,seed,step]=v
                rates.setdefault(arm,lr)
                assert rates[arm]==lr
            else:
                assert seed==17 and (arm,lr,step) not in tune
                tune[arm,lr,step]=v
    return final,tune,rates


def main():
    final,tune,rates=load()
    ticks=list(range(0,129,16))
    curves, paired, individual, changes, changes_summary, tuning = [],[],[],[],[],[]
    for arm in METHODS:
        seeds=sorted({s for a,s,t in final if a==arm})
        for t in ticks:
            vals=[final[arm,s,t] for s in seeds]
            curves.append(dict(method=METHODS[arm],lr=rates[arm],update=t,n=len(vals),pass1_pct=st.mean(vals)))
        for seed in seeds:
            d1=final[arm,seed,64]-final[arm,seed,48]
            d2=final[arm,seed,80]-final[arm,seed,64]
            changes.append(dict(method=METHODS[arm],seed=seed,pre_change_pp=d1,post_change_pp=d2,
                                post_minus_pre_pp=d2-d1))
        sub=[r for r in changes if r["method"]==METHODS[arm]]
        d,lo,hi=interval([r["post_minus_pre_pp"] for r in sub])
        changes_summary.append(dict(method=METHODS[arm],n=len(sub),mean_pre_pp=st.mean(r["pre_change_pp"] for r in sub),
                                    mean_post_pp=st.mean(r["post_change_pp"] for r in sub),mean_difference_pp=d,
                                    ci95_low_pp=lo,ci95_high_pp=hi))
    for t in ticks:
        diffs=[]
        for seed in range(101,106):
            value=final["snis",seed,t]-final["count",seed,t];diffs.append(value)
            individual.append(dict(seed=seed,update=t,snis_minus_count_pp=value))
        d,lo,hi=interval(diffs)
        paired.append(dict(update=t,n=5,snis_minus_count_pp=d,ci95_low_pp=lo,ci95_high_pp=hi))
    for lr in sorted({l for a,l,t in tune}):
        for t in range(0,97,16):
            snis,count=tune["snis",lr,t],tune["count",lr,t]
            tuning.append(dict(seed=17,lr=lr,update=t,count_pass1_pct=count,snis_pass1_pct=snis,snis_minus_count_pp=snis-count))
    assert len(curves)==36 and len(tuning)==35 and len(changes)==16
    for name,rows in [("validation-curves.csv",curves),("main-paired.csv",paired),("main-by-seed.csv",individual),
                      ("refresh-changes.csv",changes),("refresh-summary.csv",changes_summary),("tuning-seed17.csv",tuning)]:
        csv_out(name,rows)
    render_saved_figure()
    print(changes_summary); print(paired)


def render_saved_figure():
    """Re-render the two existing validation tables without opening the matrix records."""
    def read_csv(name):
        with (OUT / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    curves = read_csv("validation-curves.csv")
    paired = sorted(read_csv("main-paired.csv"), key=lambda r: int(r["update"]))
    if any(r["design"] != "post hoc" for r in curves + paired):
        raise ValueError("Expected post hoc validation tables")
    ticks = [int(r["update"]) for r in paired]
    if ticks != list(range(0, 129, 16)) or any(int(r["n"]) != 5 for r in paired):
        raise ValueError("Unexpected paired checkpoint or seed coverage")

    sys.path.insert(0, str(REPO / "src"))
    from maxrl.lag_analysis import METHOD_STYLES

    with tempfile.TemporaryDirectory() as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter

        ink, muted = "#19323d", "#4c6069"
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(10.7, 8.0), sharex=True,
                                     gridspec_kw={"height_ratios": [1.6, 1]})
        fig.subplots_adjust(left=.10, right=.975, bottom=.105, top=.73, hspace=.44)
        fig.text(.045, .975, "Countdown validation over sampler refresh", weight="bold",
                 fontsize=20, color=ink, va="top")
        fig.text(.046, .908, "Post hoc · main matrix validation pass@1 at each method's selected learning rate.",
                 color=muted, fontsize=10.8, va="top")
        for label in METHODS.values():
            records = sorted((r for r in curves if r["method"] == label), key=lambda r: int(r["update"]))
            if [int(r["update"]) for r in records] != ticks:
                raise ValueError(f"Unexpected checkpoint coverage for {label}")
            color, marker, linestyle = METHOD_STYLES["C" if label == "Count" else label]
            ax.plot(ticks, [float(r["pass1_pct"]) for r in records], color=color, marker=marker,
                    ls=linestyle, lw=1.7, ms=4.5, label=f"{label} · {float(records[0]['lr']):.0e} (n={records[0]['n']})")
        fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.038, .866),
                   ncols=4, frameon=False, columnspacing=1.6, fontsize=9.5)
        ax.set_title("Mean across available seeds", loc="left", fontsize=12, weight="bold", color=ink)
        ax.set_ylabel("Validation pass@1")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        y = [float(r["snis_minus_count_pp"]) for r in paired]
        low = [v - float(r["ci95_low_pp"]) for v, r in zip(y, paired)]
        high = [float(r["ci95_high_pp"]) - v for v, r in zip(y, paired)]
        color, marker, linestyle = METHOD_STYLES["SNIS"]
        bx.errorbar(ticks, y, yerr=[low, high], marker=marker, linestyle=linestyle, lw=1.7,
                    capsize=3, color=color, ms=4.5)
        bx.axhline(0, color="#82949b", linewidth=.9)
        bx.set_title("SNIS minus Count · five paired seeds, pointwise 95% t intervals",
                     loc="left", fontsize=12, weight="bold", color=ink)
        bx.set_ylabel("Difference (pp)")
        bx.set_xlabel("Optimizer update")
        for a in (ax, bx):
            a.axvline(64, color=muted, linestyle=":", linewidth=1.2)
            a.grid(axis="y", color="#dbe2e4", linewidth=.65)
            a.spines[["right", "top"]].set_visible(False)
            a.spines[["left", "bottom"]].set_color("#b8c5c9")
            a.tick_params(labelsize=9, color="#a9b9bd", labelcolor=muted)
        ax.annotate("Stale sampler refresh", xy=(64, .98), xycoords=("data", "axes fraction"),
                    xytext=(4, -2), textcoords="offset points", va="top", fontsize=9, color=muted)
        bx.set_xticks(ticks)
        with tempfile.NamedTemporaryFile(suffix=".pdf", dir=OUT, delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            fig.savefig(staged, metadata={"CreationDate": None, "ModDate": None})
            staged.replace(OUT / "post-hoc-sampler-age.pdf")
        finally:
            staged.unlink(missing_ok=True)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-only", action="store_true", help="Re-render the two existing A4 validation CSVs.")
    parser.add_argument("--output", type=Path, default=REPO / "results/exploratory/post-hoc-sampler-age")
    args = parser.parse_args()
    OUT = args.output
    OUT.mkdir(parents=True, exist_ok=True)
    if args.figure_only:
        render_saved_figure()
    else:
        main()
