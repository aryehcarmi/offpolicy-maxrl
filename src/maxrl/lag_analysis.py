"""Export historical results and, separately, live validation and sealed endpoint analyses."""

import argparse
import csv
import hashlib
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from .lag_ops import REPO, graph, read_json
from .lag_ops_worker import write_json

METHODS = ("fresh", "count", "snis", "uncorrected")
# Student t quantiles for two-sided 95% intervals with 1 to 4 degrees of freedom.
T975 = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105}
METHOD_STYLES = {
    "C": ("#1663a1", "s", "-"),
    "Fresh": ("#19745b", "o", "-"),
    "SNIS": ("#ab5a12", "^", "-"),
    "Uncorrected": ("#79529b", "D", "-"),
    "M-match": ("#B84689", "d", "-"),
    "S-match": ("#d17914", ">", "--"),
    "M-raw": ("#a98cc2", "x", ":"),
    "Oracle-match": ("#573495", "+", "--"),
    "Oracle-shuffle": ("#52616C", "v", "-."),
    "R2": ("#76548C", "h", "-"),
    "Capped Count": ("#b63e38", "P", "-"),
}
# The main Countdown comparison contains only these arms.
STYLE = {arm: METHOD_STYLES[arm] for arm in
         ("C", "M-match", "S-match", "M-raw", "Oracle-match", "Oracle-shuffle")}
BUDGETS = (4096, 8192, 10240, 20480, 30720, 40960)


def save_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def historical(source):
    with source.open(newline="") as f:
        raw = list(csv.DictReader(f))
    bank = {}
    for r in raw:
        if (r["experiment"], r["stage"], r["split"], r["measurement_status"]) != (
            "controlled_matrix",
            "main",
            "validation",
            "complete",
        ):
            continue
        key = (r["method"], int(r["seed"]), int(r["training_step"]))
        if key in bank:
            raise ValueError(f"Duplicate historical result {key}")
        bank[key] = int(r["pass@1_numerator"]) / int(r["pass@1_denominator"])
    shared = set.intersection(*({s for m, s, t in bank if m == arm} for arm in METHODS))
    if shared != {101, 102, 103}:
        raise ValueError("Historical paired seed intersection changed")
    rows = []
    for arm in METHODS:
        for step in sorted({t for m, s, t in bank if m == arm}):
            vals = [bank[arm, s, step] for s in sorted(shared)]
            rows.append(
                dict(
                    method=arm,
                    step=step,
                    responses=step * 256,
                    pass1=statistics.mean(vals),
                    seeds="101 102 103",
                    design="one-use historical training",
                )
            )
    replication = []
    for method in ("initial", "is", "is_sc"):
        found = [
            r
            for r in raw
            if r["experiment"] == "li_replication"
            and r["measurement_status"] == "complete"
            and r["method"] == method
        ]
        expected = 1 if method == "initial" else 3
        if len(found) != expected or len({r["seed"] for r in found}) != expected:
            raise ValueError("Incomplete replication rows")
        pubs = {float(r["li_published_reference_accuracy_fraction"]) for r in found}
        if len(pubs) != 1:
            raise ValueError("Inconsistent published reference")
        accuracy = statistics.mean(
            int(r["li_correct_completions"]) / int(r["li_total_completions"]) for r in found
        )
        replication.append(
            dict(
                method=method,
                published_percent=round(100 * pubs.pop(), 1),
                reproduced_percent=f"{accuracy * 100:.2f}",
                runs=len(found),
                panel="Li et al. replication protocol",
            )
        )
    return rows, replication, bank


def interval(differences, sizes, seed=62352):
    """Each row is one seed, each column one matched held-out puzzle."""
    arr = np.asarray(differences, dtype=np.float64)
    sizes = np.asarray(sizes)
    if arr.ndim != 2 or arr.shape[1] != len(sizes) or not arr.size or not np.isfinite(arr).all():
        raise ValueError("Expected a finite paired seed-by-puzzle matrix")
    effects = arr.mean(axis=1)
    mean = float(effects.mean())
    n = len(effects)
    if n > 5:
        raise ValueError("Unexpected training seed count")
    pair = None
    if n >= 2:
        margin = float(effects.std(ddof=1)) * T975[n - 1] / math.sqrt(n)
        pair = [mean - margin, mean + margin]
    conditional = np.zeros(10000)
    rng = np.random.default_rng(seed)
    puzzle_means = arr.mean(axis=0)
    for size in sorted(set(sizes)):
        group = puzzle_means[sizes == size]
        conditional += rng.choice(group, size=(10000, len(group)), replace=True).sum(axis=1) / len(sizes)
    interpretation = []
    if pair and pair[0] > 0:
        interpretation.append("evidence of improvement")
    if pair and pair[1] < 0.02:
        interpretation.append("incompatible with a gain of at least 2 percentage points")
    return dict(
        mean=mean,
        seed_ci95=pair,
        seed_differences=list(map(float, effects)),
        puzzle_ci95_conditional=list(map(float, np.quantile(conditional, [0.025, 0.975]))),
        interpretation="; ".join(interpretation) or "unresolved",
    )


def verify_evaluation(row):
    points = row["rows"]
    if len({x["puzzle_id"] for x in points}) != len(points) or not points:
        raise ValueError("Missing or duplicate evaluation puzzle")
    for metric in ("pass1", "pass8"):
        vals = [float(x[metric]) for x in points]
        if any(not 0 <= x <= 1 for x in vals) or not math.isclose(
            float(row[metric]), statistics.mean(vals), abs_tol=1e-7
        ):
            raise ValueError(f"Invalid prompt-averaged {metric}")
    return {x["puzzle_id"]: x for x in points}


def paired_tests(ends, task, left, right):
    seeds = sorted(
        {s for t, s, a in ends if t == task and a == left}
        & {s for t, s, a in ends if t == task and a == right}
    )
    if not seeds:
        return None
    panels, mat = [], []
    for seed in seeds:
        lhs = verify_evaluation(ends[task, seed, left])
        rhs = verify_evaluation(ends[task, seed, right])
        ids = sorted(lhs)
        panel = [(k, lhs[k]["size"]) for k in ids]
        if ids != sorted(rhs) or any(lhs[k]["size"] != rhs[k]["size"] for k in ids):
            raise ValueError("Contrast requires matching prompt IDs and strata")
        if panels and panels != panel:
            raise ValueError("Test panel differs across seeds")
        panels = panel
        mat.append([lhs[k]["pass1"] - rhs[k]["pass1"] for k in ids])
    return dict(
        task=task,
        left=left,
        right=right,
        seeds=seeds,
        paired_n=len(seeds),
        **interval(mat, [s for _, s in panels]),
    )


def load_runs(root, final):
    valid, steps, ends = [], [], {}
    for j in graph("upgrade"):
        if j.arm in {"smoke", "Old-probes", "Calibrate"} or j.lr is not None:
            continue
        path = root / j.id
        for f in sorted((path / "validation").glob("*.json")):
            row = read_json(f)
            verify_evaluation(row)
            valid.append(
                dict(
                    task=j.task,
                    arm=j.arm,
                    seed=j.seed,
                    **{k: row[k] for k in ("step", "pass1", "pass8", "responses", "tokens")},
                )
            )
        for f in sorted((path / "steps").glob("*/metrics.json")):
            row = read_json(f)
            steps.append(dict(task=j.task, arm=j.arm, seed=j.seed, **row))
        if final and (path / "complete.json").is_file() and (path / "sealed/test.json").is_file():
            end = read_json(path / "sealed/test.json")
            verify_evaluation(end)
            if len(end["rows"]) != 256:
                raise ValueError(f"Endpoint {j.id} requires exactly 256 held-out puzzles")
            ends[j.task, j.seed, j.arm] = end
    return valid, steps, ends


def diagnostics(steps):
    """Aggregate the preregistered support, direction, and solve-rate diagnostics."""
    summary = []
    puzzle_errors = []
    for r in steps:
        d = r.get("diagnostics", {})
        w = np.asarray(d.get("multipliers", []), dtype=np.float64)
        entry = {
            k: r.get(k)
            for k in (
                "task",
                "arm",
                "seed",
                "step",
                "gradient_norm",
                "requested_displacement",
                "realized_displacement",
                "zero_success_frequency",
                "one_success_frequency",
                "success_weight_ess",
            )
        }
        if len(w):
            for label, q in zip(("min", "p25", "median", "p75", "max"), (0, 0.25, 0.5, 0.75, 1)):
                entry["multiplier_" + label] = float(np.quantile(w, q))
        if (
            r["task"] == "sorting"
            and r["arm"] == "M-match"
            and d.get("old_rates") is not None
            and d.get("exact_old_rates") is not None
        ):
            from .lag_engine import multiplier

            old, live, exact_old, exact_live = (
                np.asarray(d[k], dtype=np.float64)
                for k in ("old_rates", "current_rates", "exact_old_rates", "exact_current_rates")
            )
            oracle = np.asarray(multiplier(exact_live, exact_old))
            entry.update(
                multiplier_mae=float(np.mean(np.abs(w - oracle))),
                old_rate_mae=float(np.mean(abs(old - exact_old))),
                current_rate_mae=float(np.mean(abs(live - exact_live))),
            )
            r["multiplier_mae"] = entry["multiplier_mae"]
            for i, id_ in enumerate(r["puzzle_ids"]):
                puzzle_errors.append(
                    dict(
                        seed=r["seed"],
                        step=r["step"],
                        puzzle_id=id_,
                        old_est=old[i],
                        old_exact=exact_old[i],
                        live_est=live[i],
                        live_exact=exact_live[i],
                        multiplier_est=w[i],
                        multiplier_exact=oracle[i],
                    )
                )
        summary.append(entry)
    return summary, puzzle_errors


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def line(ax, x, y, arm):
    opts = {}
    if arm in STYLE:
        color, marker, ls = STYLE[arm]
        opts.update(color=color, marker=marker, ls=ls, markersize=4)
    else:
        opts.update(marker=".", markersize=5)
    ax.plot(x, y, label=arm, **opts)


def series(ax, rows, x, arms, offset=0, paired_base=None):
    for arm in arms:
        by_step = defaultdict(list)
        for r in rows:
            if r["arm"] != arm:
                continue
            y = r["pass1"]
            if paired_base is not None:
                base = paired_base.get((r["seed"], r["step"]))
                if base is None:
                    continue
                y -= base
            by_step[r["step"]].append((r[x] + offset, 100 * y))
        if by_step:
            xy = [np.mean(by_step[k], axis=0) for k in sorted(by_step)]
            line(ax, *zip(*xy), arm)


def finish(fig, path):
    for ax in fig.axes:
        if ax.lines and ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plot().close(fig)


def render(out, hist, archive, valid, steps, ends):
    plt = plot()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for arm in METHODS:
        rows = [r for r in hist if r["method"] == arm]
        line(ax, [r["responses"] for r in rows], [r["pass1"] * 100 for r in rows], arm)
    ax.set(xlabel="Training responses", ylabel="Validation pass@1 (%)", title="One-use historical training")
    finish(fig, out / "historical-efficiency.pdf")
    cd = [r for r in valid if r["task"] == "countdown"]
    main = [r for r in cd if r["arm"] in STYLE]
    if main:
        fig, axes = plt.subplots(3, 1, figsize=(6.5, 8.2), height_ratios=(2, 1, 1))
        seeds = sorted({r["seed"] for r in main})
        ts = sorted({t for (m, s, t) in archive if m == "count" and s in seeds and t < 96})
        history = [100 * statistics.mean(archive["count", s, t] for s in seeds) for t in ts]
        shared = {r["seed"]: r["pass1"] for r in cd if r["arm"] in {"Fork", "C"} and r["step"] == 0}
        if all(s in shared for s in seeds):
            ts = ts + [96]
            history.append(100 * statistics.mean(shared[s] for s in seeds))
        axes[0].plot(
            ts,
            history,
            color=".45",
            label="Count before fork",
        )
        for ax in axes[:2]:
            ax.axvline(96, color=".55", lw=0.8, ls=":")
        series(axes[0], main, "step", ["C", "M-match", "S-match", "M-raw"], 96)
        axes[0].set(xlabel="Global update", ylabel="Live validation pass@1 (%)")
        series(
            axes[1],
            main,
            "step",
            ["M-match", "S-match", "M-raw"],
            96,
            paired_base={(r["seed"], r["step"]): r["pass1"] for r in main if r["arm"] == "C"},
        )
        axes[1].axhline(0, color=".6", lw=0.8)
        axes[1].set(xlabel="Global update", ylabel="Difference from C (pp)")
        for b in ("C", "S-match"):
            delta = paired_tests(ends, "countdown", "M-match", b)
            if delta:
                axes[2].scatter(
                    delta["seeds"], np.asarray(delta["seed_differences"]) * 100, label=f"M-match − {b}"
                )
        axes[2].set(xlabel="Paired seed", ylabel="Final test difference (pp)", xticks=range(101, 106))
        axes[2].axhline(0, color=".6", lw=0.8)
        finish(fig, out / "countdown.pdf")
    eff = [
        r
        for r in cd
        if r["arm"] in ("M-match", "Spend-on-training", "F160", "F32", "R2", "Refresh-once", "C")
    ]
    if eff:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, key, label in zip(
            axes, ("responses", "tokens"), ("Standalone acquired responses", "Generated nonpadding tokens")
        ):
            for arm in dict.fromkeys(r["arm"] for r in eff):
                arms = [r for r in eff if r["arm"] == arm]
                series(ax, arms, key, [arm])
            ax.set(xlabel=label, ylabel="Live validation pass@1 (%)")
        for x in BUDGETS:
            axes[0].axvline(x, ls=":", lw=0.5, color=".65")
        finish(fig, out / "efficiency.pdf")
    srt = [r for r in valid if r["task"] == "sorting"]
    if srt:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
        series(axes[0], srt, "step", ["C", "M-match", "Oracle-match", "Oracle-shuffle"])
        axes[0].set(xlabel="Training update", ylabel="Exact validation pass@1 (%)")
        rows = [r for r in steps if r["task"] == "sorting" and r["arm"] == "M-match"]
        grouped = defaultdict(list)
        for r in rows:
            if r.get("multiplier_mae") is not None:
                grouped[r["step"]].append(r["multiplier_mae"])
        if grouped:
            x = sorted(grouped)
            axes[1].plot(x, [statistics.mean(grouped[t]) for t in x], color=STYLE["M-match"][0])
        axes[1].set(xlabel="Training update", ylabel="Mean absolute multiplier error")
        finish(fig, out / "sorting.pdf")


def equal_budget(rows, comparisons):
    """One row per arm, averaged on the actual common seeds at a measured acquisition."""
    table = []
    for draws, arms in comparisons.items():
        records = {
            a: [r for r in rows if r["task"] == "countdown" and r["arm"] == a and r["responses"] == draws]
            for a in arms
        }
        records = {a: rs for a, rs in records.items() if rs}
        if not records:
            continue
        cohort = set.intersection(*({r["seed"] for r in rs} for rs in records.values()))
        for arm, rs in records.items():
            paired = [r for r in rs if r["seed"] in cohort]
            if len(paired) != len(cohort):
                raise ValueError(f"Duplicate acquisition checkpoint for {arm} at {draws}")
            if paired:
                table.append(
                    dict(
                        responses=draws,
                        arm=arm,
                        seeds=" ".join(map(str, sorted(cohort))),
                        paired_n=len(paired),
                        **{
                            k: statistics.mean(r[k] for r in paired)
                            for k in ("pass1", "pass8", "step", "tokens")
                        },
                    )
                )
    return table


def stratified_assignment(steps, ends):
    """Compare held-out gains by size to probe reliability on *training* puzzles of that size."""
    result = []

    def reliable(k, n):
        # Two-sided Fisher exact test conditional on the total successes in independent groups.
        total = k + n
        denom = math.comb(32, total)
        masses = [
            math.comb(16, i) * math.comb(16, total - i) / denom
            for i in range(max(0, total - 16), min(16, total) + 1)
        ]
        observed = math.comb(16, k) * math.comb(16, n) / denom
        return sum(p for p in masses if p <= observed + 1e-15) < 0.05

    counts = defaultdict(list)
    for row in steps:
        if row["task"] != "countdown" or row["arm"] != "M-match":
            continue
        diag = row.get("diagnostics", {})
        old, live = diag.get("old_rates"), diag.get("current_rates")
        if old is None or live is None:
            continue
        for pid, po, pn in zip(row["puzzle_ids"], old, live, strict=True):
            size = len(pid.partition("=")[0].split("-"))
            counts[row["seed"], size].append(reliable(round(16 * po), round(16 * pn)))
    for (seed, size), observed in sorted(counts.items()):
        for control in ("C", "S-match"):
            if not {("countdown", seed, control), ("countdown", seed, "M-match")}.issubset(ends):
                continue
            lhs = verify_evaluation(ends["countdown", seed, "M-match"])
            rhs = verify_evaluation(ends["countdown", seed, control])
            ids = [k for k, r in lhs.items() if r["size"] == size]
            if not ids:
                continue
            result.append(
                dict(
                    seed=seed,
                    size=size,
                    control=control,
                    training_puzzles=len(observed),
                    training_probe_fraction_fisher_p_below_05=statistics.mean(observed),
                    held_out_puzzles=len(ids),
                    held_out_pass1_gain=statistics.mean(lhs[k]["pass1"] - rhs[k]["pass1"] for k in ids),
                )
            )
    return result


def export(out, source, jobs, controller, final=False):
    out.mkdir(parents=True, exist_ok=True)
    hist, replication, archive = historical(source)
    save_csv(out / "historical-efficiency.csv", hist)
    save_csv(out / "li-replication.csv", replication)
    valid, steps, ends = load_runs(jobs, final)
    save_csv(out / "validation-by-seed.csv", valid)
    save_csv(out / "step-diagnostics.csv", steps)
    grouped = defaultdict(list)
    for r in valid:
        grouped[r["task"], r["arm"], r["step"]].append(r)
    aggregates = [
        dict(
            task=t,
            arm=a,
            step=k,
            seeds=" ".join(str(r["seed"]) for r in rr),
            **{col: statistics.mean(r[col] for r in rr) for col in ("pass1", "pass8", "tokens", "responses")},
        )
        for (t, a, k), rr in grouped.items()
    ]
    save_csv(out / "validation-mean.csv", aggregates)
    # Endpoint rows are only read by the explicit analysis invocation.
    test = [
        dict(task=t, seed=s, arm=a, **{k: row[k] for k in ("step", "responses", "tokens", "pass1", "pass8")})
        for (t, s, a), row in sorted(ends.items())
    ]
    save_csv(out / "test-by-seed.csv", test)
    end_groups = defaultdict(list)
    for row in test:
        end_groups[row["task"], row["arm"]].append(row)
    save_csv(
        out / "test-means.csv",
        [
            dict(
                task=t,
                arm=a,
                seeds=" ".join(str(r["seed"]) for r in rr),
                **{m: statistics.mean(r[m] for r in rr) for m in ("pass1", "pass8", "responses", "tokens")},
            )
            for (t, a), rr in end_groups.items()
        ],
    )
    budget = equal_budget(
        test, {8192: ("C", "F32", "R2", "Refresh-once"), 40960: ("M-match", "Spend-on-training", "F160")}
    )
    checkpoint_table = equal_budget(
        valid,
        {
            4096: ("C", "F32", "R2"),
            **{b: ("M-match", "Spend-on-training", "F160") for b in (10240, 20480, 30720)},
        },
    )
    save_csv(out / "equal-budget-validation.csv", checkpoint_table)
    save_csv(out / "equal-budget-test.csv", budget)
    contrasts = [
        x
        for t, a, b in (
            ("countdown", "M-match", "C"),
            ("countdown", "M-match", "S-match"),
            ("countdown", "M-raw", "C"),
            ("sorting", "Oracle-match", "C"),
            ("sorting", "Oracle-match", "Oracle-shuffle"),
            ("sorting", "M-match", "C"),
        )
        if (x := paired_tests(ends, t, a, b))
    ]
    if contrasts:
        write_json(out / "paired-contrasts.json", contrasts)
    diag, errors = diagnostics(steps)
    save_csv(out / "support-and-displacement.csv", diag)
    save_csv(out / "sorting-estimation-errors.csv", errors)
    render(out, hist, archive, valid, steps, ends)
    state = read_json(controller / "state.json", {})
    ledger = [dict(lane=s["lane"], **r) for s in state.values() for r in s.get("attempts", [])]
    save_csv(out / "worker-ledger.csv", ledger)
    save_csv(
        out / "failures-and-retries.csv",
        [
            dict(job=k, status=s["status"], attempt=s["attempt"])
            for k, s in state.items()
            if s["status"].endswith("failure") or s["status"] == "failed" or s["attempt"] > 1
        ],
    )
    lines = [
        "# Results",
        "",
        "Historical Countdown used one update per batch. Its sample-efficiency panel averages the three seeds shared by all four methods. The Li et al. replication table uses its own evaluation protocol.",
        "",
        "Countdown validation uses the live model. The vertical marker shows the fork at global update 96. Colored points below the learning curves give paired differences from Count. Endpoint scatter uses sealed test measurements for individual seeds.",
        "",
        "Efficiency is measured on distinct acquired responses and nonpadding tokens. Shared bank acquisition is charged independently to each method. The cloud ledger counts a shared generation job once.",
        "",
        "The sorting panel uses exact constrained-policy path probabilities. Oracle multipliers use privileged information. The second axis reports multiplier estimation error when measured.",
    ]
    if budget:
        by = {b["responses"]: [] for b in budget}
        for b in budget:
            by[b["responses"]].append(f"{b['arm']} {b['pass1'] * 100:.2f}% (n={b['paired_n']})")
        for responses, parts in by.items():
            lines += [
                "",
                f"At {responses:,} standalone training responses, sealed test pass@1 was "
                + ", ".join(parts)
                + ".",
            ]
    if errors:
        mae = statistics.mean(abs(x["multiplier_est"] - x["multiplier_exact"]) for x in errors)
        lines += [
            "",
            f"Across the measured sorting probes, the estimated multiplier had mean absolute error {mae:.3f} against the exact path-probability multiplier.",
        ]
    for c in contrasts:
        ci = c["seed_ci95"]
        bounds = f" (95% paired-seed interval {100 * ci[0]:+.2f} to {100 * ci[1]:+.2f} pp)" if ci else ""
        lines += [
            "",
            f"{c['task'].capitalize()} {c['left']} minus {c['right']} averaged {100 * c['mean']:+.2f} pp across {c['paired_n']} paired seeds{bounds}. The contrast is {c['interpretation']}.",
        ]
    primary = [
        c for c in contrasts if c["task"] == "countdown" and c["left"] == "M-match" and c["paired_n"] == 5
    ]
    if len(primary) == 2:
        success = all(c["seed_ci95"][0] > 0 for c in primary)
        if success:
            save_csv(out / "gain-and-probe-reliability-by-size.csv", stratified_assignment(steps, ends))
            lines += [
                "",
                "Exploratory size strata compare held-out gains with the fraction of independent training probe groups showing different solve rates (two-sided Fisher exact p < .05). The panels contain disjoint puzzles.",
            ]
        lines += [
            "",
            "Both prespecified contrasts support an assignment-specific advantage."
            if success
            else "The joint criterion for an assignment-specific advantage was unmet.",
        ]

    def positive(c):
        return c is not None and c["seed_ci95"] and c["seed_ci95"][0] > 0

    by_pair = {(c["task"], c["left"], c["right"]): c for c in contrasts}
    raw = by_pair.get(("countdown", "M-raw", "C"))
    if positive(raw) and len(primary) == 2 and not success:
        lines += [
            "",
            "The ordinary-rate assigned arm improved while the matched comparisons remained inconclusive. The observed pattern is consistent with a change in step length. The displacement table gives requested and realized lengths.",
        ]
    oracle = [by_pair.get(("sorting", "Oracle-match", b)) for b in ("C", "Oracle-shuffle")]
    estimated = by_pair.get(("sorting", "M-match", "C"))
    if all(positive(c) for c in oracle) and estimated and not positive(estimated):
        lines += [
            "",
            "The privileged oracle improved on both sorting controls while estimated assignment remained unresolved. Rate-estimation error is a plausible bottleneck on sorting.",
        ]
    (out / "captions-and-findings.md").write_text("\n".join(lines) + "\n")
    prices = [
        dict(scenario="additional AWS credit", hypothetical_usd=450),
        dict(scenario="additional cloud credits", hypothetical_usd=1000),
    ]
    save_csv(out / "hypothetical-credits.csv", prices)
    phase = []
    for j in graph("upgrade"):
        directory = jobs / j.id
        if not directory.is_dir():
            continue
        for f in sorted((directory / "validation").glob("*.json")) + (
            [directory / "sealed/test.json"] if final and (directory / "complete.json").exists() else []
        ):
            if not f.is_file():
                continue
            row = read_json(f)
            if row["step"] == 0 and j.task == "countdown" and j.arm != "Fork":
                continue
            phase.append(
                dict(
                    job=j.id,
                    seed=j.seed,
                    phase="tuning evaluation" if j.lr else "evaluation",
                    split=f.parent.name,
                    step=row["step"],
                    seconds=row.get("evaluation_seconds"),
                    eval_responses=row.get("evaluation_responses"),
                    eval_tokens=row.get("evaluation_tokens"),
                )
            )
    save_csv(out / "evaluation-ledger.csv", phase)
    billing = read_json(controller / "billing.json", {})
    actual = [dict(lane=k, **v) for k, v in billing.get("accounts", {}).items()]
    save_csv(out / "metered-cloud-cost.csv", actual)
    freeze = {
        "metrics_csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "sealed_endpoints_read": final,
    }
    # A source-only kit can live inside a different Git checkout. Only attach a
    # revision when this exact repository and the committed file bytes match.
    stamp = None
    if (REPO / ".git").exists():
        try:
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, text=True, capture_output=True)
            if head.returncode == 0:
                stamp = head.stdout.strip()
        except FileNotFoundError:
            pass
    freeze["study_base_commit"] = (read_json(controller / "config.json", {}) or {}).get("base_commit")
    refs = []
    for file in (
        "lag_engine.py",
        "lag_runtime.py",
        "lag_data.py",
        "lag_sort.py",
        "lag_ops.py",
        "lag_analysis.py",
    ):
        path = REPO / "src/maxrl" / file
        if path.exists():
            body = path.read_bytes()
            matches = [
                (i + 1, l.split("(")[0].removeprefix("def "))
                for i, l in enumerate(body.decode().splitlines())
                if l.startswith("def ")
            ]
            stored = (subprocess.run(["git", "show", f"{stamp}:src/maxrl/{file}"],
                                     cwd=REPO, capture_output=True) if stamp else None)
            refs.append(
                dict(
                    file=f"src/maxrl/{file}",
                    git_commit=stamp if stored is not None and stored.returncode == 0 and stored.stdout == body else None,
                    sha256=hashlib.sha256(body).hexdigest(),
                    functions=matches,
                )
            )
    write_json(out / "provenance.json", dict(**freeze, code=refs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    default = REPO.parent / "lag-window-artifacts"
    p.add_argument("--out", type=Path, default=default / "paper")
    p.add_argument("--jobs", type=Path, default=default / "jobs")
    p.add_argument("--controller", type=Path, default=default / "controller")
    p.add_argument("--metrics", type=Path, default=REPO / "results/matrix/metrics.csv")
    p.add_argument("--final", action="store_true", help="Include sealed tests for completed jobs")
    args = p.parse_args()
    export(args.out, args.metrics, args.jobs, args.controller, args.final)


if __name__ == "__main__":
    main()
