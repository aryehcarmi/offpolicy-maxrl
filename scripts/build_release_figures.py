"""Assemble the released study figures from exported endpoints and the prior figure packet.

Run with the project's matplotlib environment; Poppler provides pdfseparate, pdfunite and pdftoppm.
The final validation pages can be read from the figure directory, or supplied as the earlier packet and the two-page sorting validation report.
"""
import argparse
import csv
import math
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


INK, GRAY = "#19323d", "#475e68"
STYLES = {
    "C": ("Count", "#1663a1", "s"), "Fresh": ("Fresh", "#19745b", "o"),
    "F32": ("Fresh (F32)", "#19745b", "o"), "R2": ("Twice-used Count", "#76548c", "h"),
    "Refresh-once": ("Refresh-once", "#bd4b19", "o"), "SNIS": ("SNIS", "#ab5a12", "^"),
    "M-match": ("M-match", "#b84689", "d"), "S-match": ("S-match", "#d17914", ">"),
    "Oracle-match": ("Oracle-match", "#573495", "+"), "Oracle-shuffle": ("Oracle-shuffle", "#52616c", "v"),
    "Fresh-1e-6": ("Fresh 1e−6", "#19745b", "o"),
}
ORIGINAL = ("C", "Fresh", "SNIS", "M-match", "Oracle-match", "Oracle-shuffle")
CD = ("C", "M-match", "S-match", "Refresh-once", "F32", "R2")
SLUGS = [
    "countdown-updates", "countdown-responses", "sorting-updates", "sorting-responses",
    "learning-rate-sweeps", "capped-count-training", "countdown-efficiency", "twice-used-validation",
    "sorting-median-label", "twice-used-peak-batches", "countdown-multiplier", "post-hoc-sampler-age",
    "tuning-step-lengths", "refresh-once-step-lengths", "refresh-once-validation",
    "countdown-validation-and-test", "countdown-paired-contrasts", "sorting-validation-and-test",
    "sorting-permutation-rescoring", "primary-contrast-uncertainty", "refresh-once-paired-endpoints",
]


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def file_name(index):
    return f"{index:02d}-{SLUGS[index-1]}"


def title(fig, heading, sub):
    fig.text(.059, .958, heading, fontsize=21, fontweight="bold", color=INK, va="top")
    fig.text(.060, .902, sub, fontsize=10.1, color=GRAY, va="top")


def foot(fig, *lines):
    for i, line in enumerate(reversed(lines)):
        fig.text(.060, .034 + i * .026, line, fontsize=9.1, color=GRAY)


def style(ax, grid="y"):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#a8b8be")
    ax.tick_params(colors=GRAY, labelsize=9)
    ax.grid(axis=grid, color="#e2e8e9", lw=.7)
    ax.set_axisbelow(True)


def save(fig, output):
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def median_table(release, path):
    data = [r for r in rows(release/"analysis/sorting/per-label.csv") if r["panel"] == "validation" and
            int(r["seed"]) in range(201,206)]
    base = [r for r in data if int(r["update"]) == 0]
    identities = {json.loads((release/"sorting"/r["job"]/"validation/000000.json").read_text())["checkpoint_id"] for r in base}
    if len(base) != 33 or len(identities) != 1:
        raise ValueError("Missing baseline or inconsistent baseline checkpoint")
    for label in "ABC":
        probabilities = [float(r["median_"+label+"_mean_p"]) for r in base]
        if max(probabilities)-min(probabilities) > 3e-7:
            raise ValueError("Unexpected spread in baseline label probabilities")
    for r in data:
        if [int(r["median_"+label+"_n"]) for label in "ABC"] != [45,43,40]:
            raise ValueError("Unexpected validation label counts")
    endpoint = {(r["arm"], int(r["seed"])): r for r in data if int(r["update"]) == 64}
    assert len(endpoint) == 33
    def vals(records):
        p = [100 * statistics.mean(float(r["median_"+label+"_mean_p"]) for r in records) for label in "ABC"]
        return p + [sum(p)]
    tab = [("Baseline (all arms)", "0", "201–205", vals(base))]
    for arm in (*ORIGINAL, "Fresh-1e-6"):
        group = [v for (a,_),v in endpoint.items() if a == arm]
        seeds = sorted(int(r["seed"]) for r in group)
        tab.append((STYLES[arm][0], "64", f"{seeds[0]}–{seeds[-1]}", vals(group)))
    for arm in ("Fresh","Fresh-1e-6"):
        for (a,seed),r in sorted(endpoint.items()):
            if a == arm:
                tab.append((f"{STYLES[a][0]} · seed {seed}", "64", str(seed), vals([r])))
    fig,ax = plt.subplots(figsize=(11.2,9.6))
    title(fig, "Sorting validation by median label", "Mean exact solve probability by median label. A policy that ignores the numbers has A + B + C = 100%.")
    fig.subplots_adjust(left=.059, right=.96, top=.845, bottom=.138)
    ax.axis("off"); ax.set_xlim(0,1); ax.set_ylim(len(tab)-.48,-1.34)
    cols=[(.008,"Method","left"),(.31,"Update","center"),(.41,"Seeds","center"),
          (.57,"A (45)","right"),(.70,"B (43)","right"),(.83,"C (40)","right"),(.99,"A + B + C","right")]
    ax.axvspan(.854,1,color="#edf3f4",zorder=0)
    for x,h,a in cols: ax.text(x,-1,h,ha=a,va="center",color=INK,fontsize=10.2,weight="bold")
    for i,(label,update,seed,v) in enumerate(tab):
        fmt=[f"{x:.6f}%" if 0 < x < .01 else f"{x:.2f}%" for x in v]
        for j,(txt,(x,_,a)) in enumerate(zip([label,update,seed,*fmt],cols)):
            ax.text(x,i,txt,ha=a,va="center",fontsize=10.15,color=INK if j not in (1,2) else GRAY,
                    weight="semibold" if j==6 else "normal")
        sep = i in (0, 7, 12)
        ax.axhline(i+.5, color="#98adb4" if sep else "#e1e7e8", lw=1 if sep else .55)
    foot(fig, "Each arm mean weights its seeds equally. The original Fresh rate is 1e−4. Fresh 1e−6 was added Dec 7, exploratory.",
         "All 33 exports used the same baseline checkpoint. Class means differ by less than 0.00003 percentage points across exports.")
    save(fig,path)


def display_name(arm):
    return STYLES[arm][0]


def endpoint_points(release, task):
    data=rows(release/"analysis"/task/"endpoints.csv")
    result={}
    if task=="countdown":
        arms,seeds = CD,tuple(range(101,106))
        for r in data:
            a,s = r["arm"],int(r["seed"])
            if a in arms and s in seeds:
                for m in ("pass1","pass8"):
                    key=(r["split"],m,s,a)
                    if key in result: raise ValueError(f"Duplicate {key}")
                    result[key]=100*float(r[m]) if r[m] else math.nan
    else:
        arms,seeds = (*ORIGINAL,"Fresh-1e-6"),tuple(range(201,206))
        for r in data:
            a,s=r["arm"],int(r["seed"])
            if a in arms and s in seeds:
                for split in ("validation","test"):
                    for m in ("pass1","pass8"):
                        k=(split,m,s,a)
                        if k in result: raise ValueError(f"Duplicate {k}")
                        result[k]=100*float(r[split+"_"+m])
    for split in ("validation","test"):
        for m in ("pass1","pass8"):
            for s in seeds:
                for a in arms:
                    observed=math.isfinite(result.get((split,m,s,a),math.nan))
                    should_have = not (task=="sorting" and a=="Fresh-1e-6" and s>203)
                    if observed!=should_have:raise ValueError(f"Unexpected {split} {task} {s} {a} {m} coverage.")
    return arms,seeds,result


def endpoints(release, task, path):
    arms,seeds,v=endpoint_points(release,task)
    fig,axes=plt.subplots(2,2,figsize=(11.5,8.3),sharey="row",sharex=True)
    fig.subplots_adjust(left=.095,right=.96,bottom=.17,top=.735,wspace=.12,hspace=.26)
    n_test="256" if task=="countdown" else str(int(rows(release/"analysis/sorting/endpoints.csv")[0]["test_puzzles"]))
    sub=(f"Frozen seed checkpoints on 128 validation puzzles and {n_test} held-out puzzles. Each symbol is one seed and method."
         if task=="countdown" else f"Exact solve probability on the 128 validation and {n_test} held-out puzzles at update 64.")
    title(fig,task.capitalize()+" endpoints by seed",sub)
    legend=[]
    for a in arms:
        name,col,marker=STYLES[a]
        legend.append(Line2D([],[],color=col,marker=marker,linestyle="none",label=name,
                    markerfacecolor="none" if a=="Fresh-1e-6" else col,ms=7))
    fig.legend(handles=legend,loc="upper left",bbox_to_anchor=(.05,.869),ncols=4,frameon=False,
               handletextpad=.28,columnspacing=1.5,fontsize=9.6)
    for i,m in enumerate(("pass1","pass8")):
        all_y=[z for (spl,met,s,a),z in v.items() if met==m and math.isfinite(z)]
        sorting=task=="sorting"
        pad=(max(all_y)-min(all_y))*.15
        low=0 if not sorting or m=="pass8" else max(0,int((min(all_y)-pad)//2)*2)
        high=100 if sorting and m=="pass8" else min(100,max(all_y)+max(pad,1))
        for j,split in enumerate(("validation","test")):
            ax=axes[i,j]; style(ax)
            for ix,a in enumerate(arms):
                name,col,marker=STYLES[a]; x=np.arange(len(seeds))+(ix-(len(arms)-1)/2)*.077
                y=[v.get((split,m,s,a),math.nan) for s in seeds]
                ax.plot(x,y,ls="none",color=col,marker=marker,ms=6.5,markeredgewidth=1.25,
                        markerfacecolor="none" if a=="Fresh-1e-6" else col)
            if sorting:
                ax.axhline(100*(1/3 if m=="pass1" else 1-(2/3)**8), color=GRAY,lw=.85,ls=(0,(3,3)),zorder=0)
            ax.set_ylim(low - (0.8 if low==0 else 0),high)
            ax.set_xlim(-.47,len(seeds)-.53); ax.set_xticks(np.arange(len(seeds)),seeds)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5)); ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
            if i==0: ax.set_title(split.capitalize(),color=INK,loc="left",weight="bold",fontsize=12)
            if j==0:ax.set_ylabel("pass@1" if i==0 else "pass@8",color=INK)
            if i==1:ax.set_xlabel("Training seed",color=GRAY)
    if task=="countdown":
        foot(fig,"Validation used 8 answers per puzzle and held-out testing used 16. Both report the same pass@1 and pass@8 estimands.",
             "Twice-used Count uses update 64, including the recovered test for seed 105. All other arms use update 32.")
    else:
        foot(fig,"Pass@1 is the declared selection metric. The dashed lines mark uniform guessing at 33.33% and 96.10%, respectively.",
             "The six original arms span seeds 201–205. Fresh 1e−6 was added Dec 7, exploratory, on seeds 201–203.")
    save(fig,path)


def permutation_table(release,path):
    data=rows(release/"analysis/sorting/permutation-means.csv")
    scores={(r['arm'],int(r['seed'])):float(r["mean_exact_solve_probability"])*100 for r in data
            if r["status"]=="scored" and int(r["assignments"])==768 and int(r["update"])==64}
    if set(scores)!={(a,s) for a in ORIGINAL for s in range(201,206)} or len(data)!=30:
        raise ValueError("Missing permutation checkpoint or wrong assignment count")
    fig,ax=plt.subplots(figsize=(11.1,6.6))
    fig.subplots_adjust(left=.06,right=.96,bottom=.26,top=.755)
    title(fig,"Sorting under all six label assignments","Exact validation pass@1 after assigning each of 128 number sets to labels in every possible order.")
    cols=[.012,.30,.44,.56,.68,.80,.965]
    ax.set_xlim(0,1);ax.set_ylim(5.6,-1.29);ax.axis("off")
    ax.axvspan(.855,1,color="#edf3f4",zorder=0)
    for j,(x,t) in enumerate(zip(cols,["Method","201","202","203","204","205","Mean"])):
        ax.text(x,-1,t,weight="bold",ha="left" if j==0 else "right",va="center",color=INK,fontsize=12)
    for i,a in enumerate(ORIGINAL):
        name,c,marker=STYLES[a]; vals=[scores[a,s] for s in range(201,206)]
        ax.plot(.014,i,marker=marker,color=c,ms=8)
        ax.text(.04,i,name,va="center",fontsize=11.6,color=INK)
        for j,(x,z) in enumerate(zip(cols[1:],[*vals,statistics.mean(vals)])):
            ax.text(x,i,f"{z:.2f}%",ha="right",va="center",fontsize=11.6,color=INK,weight="bold" if j==5 else "normal")
        ax.axhline(i+.5,lw=.7,color="#cfdbdd")
    foot(fig,"A policy that ignores the numbers scores exactly 33⅓% on this balanced panel. Means weight all five seeds equally.",
         "Each value uses the original arm’s update-64 checkpoint and all 768 assignments. This diagnostic uses validation numbers.")
    save(fig,path)


def paired(release,path):
    rs=rows(release/"analysis/countdown/paired-summary.csv")
    rs=[r for r in rs if r["metric"] in ("pass1","pass@1")]
    ordered=list(dict.fromkeys((r["left"],r["right"]) for r in rs))
    if not ordered:raise ValueError("No paired pass@1 rows")
    paired_rows={(r["left"],r["right"],r["split"]):r for r in rs}
    fig,axes=plt.subplots(1,2,figsize=(11.25,max(6.55,2.85+.7*len(ordered))),sharey=True,sharex=True)
    fig.subplots_adjust(left=.32,right=.96,top=.78,bottom=.19,wspace=.12)
    title(fig,"Paired differences in Countdown pass@1","Each contrast subtracts the second arm from the first within seed. Positive values favor the first arm.")
    labels=[]
    for l,r in ordered:
        labels.append(f"{display_name(l)} − {display_name(r)}")
    y=np.arange(len(ordered))
    for ax,split in zip(axes,("validation","test")):
        for pos,(l,r) in enumerate(ordered):
            result=paired_rows[l,r,split]
            mean=float(result["mean_pp"]);lo=float(result["lower95_pp"]);hi=float(result["upper95_pp"])
            if int(result["n"]) != 5:
                raise ValueError(f"Incomplete paired comparison for {l} minus {r} on {split}")
            name,col,marker=STYLES[l]
            ax.errorbar(mean,pos,xerr=[[max(0,mean-lo)],[max(0,hi-mean)]],marker=marker,ls="none",color=col,ecolor=col,
                        ms=6.6,capsize=4,elinewidth=1.5)
        style(ax,grid="x");ax.axvline(0,color=GRAY,ls="--",lw=.8,zorder=0)
        ax.set_title(split.capitalize(),loc="left",weight="bold",fontsize=12,color=INK)
        ax.set_xlabel("Difference (percentage points)");ax.set_ylim(len(y)-.5,-.5)
        ax.set_yticks(y,labels);ax.tick_params(axis="y",length=0,pad=7)
    r2=paired_rows["R2","C","test"]
    foot(fig,"Whiskers are two-sided 95% paired-t intervals. Every contrast weights the five paired seeds equally.",
         f"On test, twice-used Count minus Count was {float(r2['mean_pp']):+.2f} percentage points "
         f"(95% interval {float(r2['lower95_pp']):+.2f} to {float(r2['upper95_pp']):+.2f}).")
    save(fig,path)


def uncertainty(release, path):
    cd=rows(release/"analysis/countdown/paired-summary.csv")
    sort=rows(release/"analysis/sorting/paired-contrasts.csv")
    pairs=[]
    for task,left,right in (("Countdown","M-match","C"),("Countdown","M-match","S-match"),
                            ("Sorting","Oracle-match","C"),("Sorting","Oracle-match","Oracle-shuffle"),
                            ("Sorting","M-match","C")):
        for split in ("validation","test"):
            if task=="Countdown":
                item,=[r for r in cd if (r["split"],r["left"],r["right"],r["metric"])==(split,left,right,"pass1")]
                cols=("mean_pp","lower95_pp","upper95_pp","puzzle_lower95_pp","puzzle_upper95_pp")
            else:
                item,=[r for r in sort if (r["panel"],r["left"],r["right"],r["metric"])==(split,left,right,"pass@1")]
                cols=("mean_pp","seed_t95_low_pp","seed_t95_high_pp","conditional_puzzle_boot95_low_pp","conditional_puzzle_boot95_high_pp")
            pairs.append((task,left,right,split,*[float(item[k]) for k in cols]))
    fig,axes=plt.subplots(1,2,figsize=(11.4,7.7),sharey=True)
    fig.subplots_adjust(left=.31,right=.965,top=.77,bottom=.17,wspace=.15)
    title(fig,"Paired accuracy differences across seeds and puzzles",
          "Pass@1 difference in percentage points. Each comparison uses the same five training seeds on each panel.")
    labels=[]
    for i in range(0,len(pairs),2):
        task,left,right,*_=pairs[i]
        labels.append(f"{task} · {display_name(left)} − {display_name(right)}")
    for ax,split in zip(axes,("validation","test")):
        for i,(_,left,right,panel,estimate,lo,hi,bootlo,boothi) in enumerate(r for r in pairs if r[3]==split):
            col=STYLES[left][1]
            ax.hlines(i,bootlo,boothi,color="#90a5af",lw=2.2)
            ax.hlines(i,lo,hi,color=col,lw=6)
            ax.plot(estimate,i,marker=STYLES[left][2],color=INK,ms=6.2)
        style(ax,grid="x");ax.axvline(0,color=GRAY,ls="--",lw=.85,zorder=0)
        ax.set_title(split.capitalize(),loc="left",fontsize=12,weight="bold",color=INK)
        ax.set_xlim(-6.3,7.1);ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(labels)-.4,-.55)
        ax.set_xlabel("Difference (percentage points)")
        ax.tick_params(axis="y",length=0)
    foot(fig,"Thick colored segments show paired 95% t intervals across seeds. Thin gray segments show paired 95% bootstrap intervals over puzzles,",
         "conditional on the five trained seeds. Symbols mark the seed-mean difference. The two intervals quantify different sources of variation.")
    save(fig,path)


def r1_endpoint(release, path):
    data=[r for r in rows(release/"analysis/countdown/paired-by-seed.csv")
          if r["left"]=="Refresh-once" and r["right"]=="C" and r["metric"]=="pass1"]
    stats={r["split"]:r for r in rows(release/"analysis/countdown/R1-prediction.csv")}
    fig,axes=plt.subplots(1,2,figsize=(11.2,6.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.13,right=.96,bottom=.20,top=.74,wspace=.15)
    title(fig,"Refresh-once against its one-point prediction",
          "Pass@1 difference from Count at 8,192 training responses. Each point compares the two checkpoints for the same seed.")
    for ax,split in zip(axes,("validation","test")):
        r=stats[split];mu,lo,hi=[float(r[k]) for k in ("mean_pp","lower95_pp","upper95_pp")]
        ax.axvspan(-1,1,color="#e8f0ef",zorder=0)
        ax.axvline(0,ls="--",lw=.9,color=GRAY)
        for v in data:
            if v["split"]==split:
                ax.plot(float(v["difference_pp"]),int(v["seed"])-101,color=STYLES["Refresh-once"][1],marker="o",ls="none",ms=6)
        ax.errorbar(mu,5,xerr=[[mu-lo],[hi-mu]],color=INK,marker="s",capsize=5,lw=1.6)
        ax.set_title(f"{split.capitalize()} · mean {mu:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]",loc="left",fontsize=11.1,
                     color=INK,weight="bold")
        ax.set_xlabel("Refresh-once minus Count (percentage points)")
        ax.set_yticks(range(6),["Seed "+str(seed) for seed in range(101,106)]+["Mean"])
        ax.set_ylim(5.7,-.52);ax.tick_params(axis="y",length=0)
        style(ax,grid="x")
    foot(fig,"The shaded band marks the prespecified prediction: the absolute five-seed mean difference is within 1 percentage point on each endpoint.",
         "The black whisker is the two-sided paired 95% t interval across five seeds. Both observed means fall inside the band.")
    save(fig,path)


def split_pdf(source, dest):
    subprocess.run(["pdfseparate",str(source),str(dest/"page-%d.pdf")],check=True)


def assemble(release, dest, prior_zip=None, sorting_curves=None):
    dest.mkdir(parents=True, exist_ok=True)
    if bool(prior_zip) != bool(sorting_curves):
        raise ValueError("Supply both the prior packet and two-page sorting report together.")
    if prior_zip is None:
        for index in range(1, 16):
            if index == 9:
                continue
            name = file_name(index) + ".pdf"
            source = release / "figures" / name
            if source.resolve() != (dest / name).resolve():
                shutil.copyfile(source, dest / name)
            elif not source.is_file():
                raise FileNotFoundError(source)
    else:
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            prior, sorting = stage / "prior", stage / "sorting"
            prior.mkdir()
            sorting.mkdir()
            if zipfile.is_zipfile(prior_zip):
                with zipfile.ZipFile(prior_zip) as package:
                    snapshot = stage / "prior.pdf"
                    snapshot.write_bytes(package.read("figures.pdf"))
            else:
                snapshot = prior_zip
            split_pdf(snapshot, prior)
            split_pdf(sorting_curves, sorting)
            if len(list(prior.glob("page-*.pdf"))) != 15 or len(list(sorting.glob("page-*.pdf"))) != 2:
                raise ValueError("Unexpected validation packet or sorting report")
            for index in range(1, 16):
                if index != 9:
                    source = sorting / f"page-{index - 2}.pdf" if index in (3, 4) else prior / f"page-{index}.pdf"
                    shutil.copyfile(source, dest / (file_name(index) + ".pdf"))
    median_table(release,dest/(file_name(9)+".pdf"))
    endpoints(release,"countdown",dest/(file_name(16)+".pdf"))
    paired(release,dest/(file_name(17)+".pdf"))
    endpoints(release,"sorting",dest/(file_name(18)+".pdf"))
    permutation_table(release,dest/(file_name(19)+".pdf"))
    uncertainty(release,dest/(file_name(20)+".pdf"))
    r1_endpoint(release,dest/(file_name(21)+".pdf"))
    source=[dest/(file_name(i)+".pdf") for i in range(1,len(SLUGS)+1)]
    subprocess.run(["pdfunite",*map(str,source),str(dest/"figures.pdf")],check=True)
    for f in source:
        subprocess.run(["pdftoppm","-singlefile","-png","-r","128",str(f),str(f.with_suffix(""))],check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    release = Path(__file__).resolve().parents[1] / "results/lag-window"
    parser.add_argument("--release", type=Path, default=release)
    parser.add_argument("--output", type=Path, help="Defaults to the release figures directory.")
    parser.add_argument("--prior-zip", type=Path, help="Optional 15-page validation PDF or its ZIP.")
    parser.add_argument("--sorting-curves", type=Path, help="Two-page sorting validation PDF, paired with --prior-zip.")
    args = parser.parse_args()
    assemble(args.release, args.output or args.release / "figures", args.prior_zip, args.sorting_curves)
