"""Generate poster tables from Git blobs at a single revision."""

import argparse
import collections
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/poster/numbers.md"


def read_text(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT).decode("utf-8")


def read_json(ref, path):
    return json.loads(read_text(ref, path))


def read_csv(ref, path):
    return list(csv.DictReader(io.StringIO(read_text(ref, path))))


def has_blob(ref, path):
    return subprocess.run(["git", "cat-file", "-e", f"{ref}:{path}"], cwd=ROOT,
                          stderr=subprocess.DEVNULL).returncode == 0


def source(path):
    return f"[{path}](../../{path})"


def matrix_numbers(ref):
    matrix = "results/matrix/"
    tests_path = matrix + "final-test-by-seed.csv"
    baseline_path = matrix + "untrained-test-baseline.json"
    primary_path = matrix + "primary-result.json"
    frozen_path = matrix + "frozen.json"
    weights_path = matrix + "weight-audit.csv"
    tests = read_csv(ref, tests_path)
    baseline = read_json(ref, baseline_path)
    primary = read_json(ref, primary_path)
    frozen = read_json(ref, frozen_path)
    weights = read_csv(ref, weights_path)
    methods = {"fresh": "Fresh", "count": "Count", "snis": "SNIS", "uncorrected": "Uncorrected"}
    base1 = baseline["metrics"]["pass@1"]
    base8 = baseline["metrics"]["pass@8"]
    test_by_run = {}
    for row in tests:
        key = (row["method"], int(row["training_seed"]))
        if key in test_by_run:
            raise ValueError(f"Duplicate final test record for {key}")
        test_by_run[key] = (float(row["pass_at_1"]), float(row["pass_at_8"]))
    planned = {(m, s) for m, seeds in frozen["main_seeds"].items() for s in seeds}
    if set(test_by_run) != planned:
        raise ValueError("Final test records differ from the frozen method and seed assignments")

    lines = [
        "## Matrix test results",
        "",
        f"The pinned untrained checkpoint scored **{base1:.2%} pass@1** "
        f"({baseline['correct_responses']:,}/{baseline['metrics']['responses']:,} responses) and "
        f"**{base8:.2%} pass@8** on {baseline['metrics']['prompts']} test puzzles with "
        f"{baseline['responses_per_puzzle']} draws per puzzle and sampling seed {baseline['evaluation_seed']}. "
        f"This single evaluation supplies the descriptive baseline for both gain columns. {source(baseline_path)}",
        "",
        "### Individual training seeds",
        "",
        f"Gains are trained minus untrained in percentage points (pp) on the same test panel. "
        f"{source(tests_path)} · {source(baseline_path)}",
        "",
        "| Method | Training seed | Test pass@1 | Gain (pp) | Test pass@8 | Gain (pp) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, name in methods.items():
        for seed in sorted(frozen["main_seeds"][method]):
            p1, p8 = test_by_run[method, seed]
            lines.append(f"| {name} | {seed} | {p1:.2%} | {100*(p1-base1):+.2f} | "
                         f"{p8:.2%} | {100*(p8-base8):+.2f} |")

    lines += [
        "",
        "### Across training seeds",
        "",
        f"Means give each training seed equal weight. SD is the sample standard deviation across seeds "
        f"in percentage points. {source(tests_path)} · {source(baseline_path)}",
        "",
        "| Method | Seeds | Mean pass@1 | SD (pp) | Mean gain (pp) | Mean pass@8 | SD (pp) | Mean gain (pp) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, name in methods.items():
        seeds = sorted(frozen["main_seeds"][method])
        p1, p8 = zip(*(test_by_run[method, s] for s in seeds))
        mean1, mean8 = statistics.mean(p1), statistics.mean(p8)
        lines.append(
            f"| {name} | {', '.join(map(str, seeds))} | {mean1:.2%} | {100*statistics.stdev(p1):.2f} | "
            f"{100*(mean1-base1):+.2f} | {mean8:.2%} | {100*statistics.stdev(p8):.2f} | "
            f"{100*(mean8-base8):+.2f} |"
        )

    lines += [
        "",
        "### Fresh minus Uncorrected",
        "",
        f"Descriptive paired differences use the training seeds shared by both methods. {source(tests_path)}",
        "",
        "| Training seed | Pass@1 difference (pp) | Pass@8 difference (pp) |",
        "| --- | ---: | ---: |",
    ]
    fresh_gaps = []
    for seed in sorted(set(frozen["main_seeds"]["fresh"]) & set(frozen["main_seeds"]["uncorrected"])):
        f1, f8 = test_by_run["fresh", seed]
        u1, u8 = test_by_run["uncorrected", seed]
        fresh_gaps.append((f1-u1, f8-u8))
        lines.append(f"| {seed} | {100*(f1-u1):+.2f} | {100*(f8-u8):+.2f} |")
    d1, d8 = zip(*fresh_gaps)
    lines.append(f"| **Mean** | **{100*statistics.mean(d1):+.2f}** | **{100*statistics.mean(d8):+.2f}** |")

    lines += [
        "",
        "### Prespecified primary contrast",
        "",
        f"Final test pass@1, SNIS minus Count within each matched training seed. {source(primary_path)}",
        "",
        "| Training seed | Paired difference (pp) |",
        "| --- | ---: |",
    ]
    for row in sorted(primary["per_seed"], key=lambda r: r["seed"]):
        gap = row["snis_minus_count_pass@1"]
        if not math.isclose(gap, test_by_run["snis", row["seed"]][0] - test_by_run["count", row["seed"]][0]):
            raise ValueError(f"Primary contrast disagrees with final test for seed {row['seed']}")
        lines.append(f"| {row['seed']} | {100*gap:+.2f} |")
    lines.append(f"| **Mean** | **{100*primary['mean_snis_minus_count']:+.2f}** |")
    seed_lo, seed_hi = primary["paired_training_seed_t_ci95"]
    puzzle_lo, puzzle_hi = primary["paired_puzzle_bootstrap_ci95"]
    lines += [
        "",
        f"The paired 95% t interval across training seeds was **[{100*seed_lo:+.2f}, {100*seed_hi:+.2f}] pp**. "
        f"The paired 95% bootstrap interval across test puzzles, holding the trained checkpoints fixed, was "
        f"**[{100*puzzle_lo:+.2f}, {100*puzzle_hi:+.2f}] pp** ({primary['bootstrap_repeats']:,} resamples). "
        f"{source(primary_path)}",
        "",
        "## Learning-rate tuning",
        "",
        f"Each cell is mean validation pass@1 at updates 64, 80 and 96. Bold marks the frozen rate for each method. "
        f"{source(frozen_path)}",
        "",
        "| Learning rate | " + " | ".join(methods.values()) + " |",
        "| --- | " + " | ".join(["---:"] * len(methods)) + " |",
    ]
    scores = {(trial["method"], trial["lr"]): trial["score"] for trial in frozen["tune"]}
    for lr in sorted({trial["lr"] for trial in frozen["tune"]}):
        cells = [f"{lr:g}".replace("e-0", "e-")]
        for method in methods:
            score = f"{scores[method, lr]:.2%}"
            cells.append(f"**{score}**" if lr == frozen["rates"][method] else score)
        lines.append("| " + " | ".join(cells) + " |")
    rates = [f"{frozen['rates'][m]:g}".replace("e-0", "e-") for m in methods]
    lines.append("| **Frozen rate** | " + " | ".join(rates) + " |")

    bands = ("0", "1-3", "4-15", "16-31", "32-63")
    lines += [
        "",
        "## Concentration of raw puzzle masses",
        "",
        f"For each update, the largest share is the largest puzzle mass divided by the sum of the 32 puzzle masses. "
        f"Each cell is the median of that share across updates and seeds within a method, cycle and lag band. "
        f"{source(weights_path)}",
        "",
        "| Method | Cycle | " + " | ".join("Lag " + b.replace("-", "–") for b in bands) + " |",
        "| --- | --- | " + " | ".join(["---:"] * len(bands)) + " |",
    ]
    by_band = collections.defaultdict(list)
    for row in weights:
        if row["largest_m_share"]:
            key = (row["method"], int(row["cycle"]), row["lag_band"])
            by_band[key].append(float(row["largest_m_share"]))
    for method in ("count", "snis", "uncorrected"):
        for cycle in (1, 2):
            cells = [methods[method], str(cycle)]
            for band in bands:
                shares = by_band[method, cycle, band]
                cells.append(f"{statistics.median(shares):.2%}" if shares else "Missing")
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def mechanism_numbers(ref, panel):
    path = f"results/mechanism/{panel}/summary.json"
    data = read_json(ref, path)
    if data["panel"] != panel:
        raise ValueError(f"Wrong panel in {path}")

    def interval(cell):
        low, high = cell["ci95"]
        return f"{cell['estimate']:.7g} [{low:.7g}, {high:.7g}]"

    labels = {
        "count": "Count",
        "snis": "SNIS",
        "uncorrected": "Uncorrected",
        "assigned": "Count × estimated multiplier",
        "shuffled": "Shuffled multipliers",
        "difficulty": "Difficulty only",
        "known_t": "Known t (benchmark)",
    }
    lines = [f"## Mechanism study · {panel.capitalize()}", ""]
    for key, title in (("column1", "No drift"), ("column2", "Induced drift")):
        col = data["columns"][key]
        if col["panel"] != panel or col["column"] != key:
            raise ValueError(f"Wrong column metadata in {path}")
        lines.extend([
            f"### {title}", "",
            f"{col['puzzles']} puzzles, {col['batches']} candidate batches and "
            f"{col['bootstrap_replicates']:,} bootstrap replicates. Each cell gives the estimate "
            f"and its 95% percentile interval. The fitted scale applies to the method's batch "
            f"update. The discovery target-to-sampler solve-rate ratio used by the difficulty "
            f"control is **{col['r']:.7g}**. {source(path)}", "",
            "| Method | Raw batch error [95% CI] | Scaled batch error [95% CI] | Fitted scale |",
            "|---|---:|---:|---:|",
        ])
        for method, name in labels.items():
            if key == "column1" and method == "known_t":
                continue
            cell = col["methods"][method]
            lines.append(f"| {name} | {interval(cell['batch_error_unscaled'])} | "
                         f"{interval(cell['batch_error_scaled'])} | {col['scalars'][method]:.7g} |")
        lines.extend([
            "", f"Positive paired differences favor the estimated multiplier. {source(path)}", "",
            "| Paired difference | Outcome | Raw difference [95% CI] | Scaled difference [95% CI] |",
            "|---|---|---:|---:|",
        ])
        for contrast, label in (("count_minus_assigned", "Count − assigned"),
                                ("shuffled_minus_assigned", "Shuffled − assigned")):
            for metric, outcome in (("batch_error", "Batch error"),
                                    ("mean_error_product", "Even/odd mean-update error product")):
                prefix = f"{contrast}:{metric}"
                pairs = col["primary_differences"]
                lines.append(f"| {label} | {outcome} | {interval(pairs[prefix + '_unscaled'])} | "
                             f"{interval(pairs[prefix + '_scaled'])} |")
        lines.append("")
    return lines


def confirmation_predictions(ref):
    path = "results/mechanism/confirmation/summary.json"
    predictions_path = "results/mechanism/predictions.md"
    frozen_path = "results/mechanism/discovery/frozen.json"
    data = read_json(ref, path)
    receipt = data["predictions"]
    approved_text = read_text(ref, predictions_path)
    approved_sha = hashlib.sha256(approved_text.encode()).hexdigest()
    frozen_text = read_text(ref, frozen_path)
    frozen_sha = hashlib.sha256(frozen_text.encode()).hexdigest()
    # These rules implement this exact precommitted list of seven predictions.
    if (approved_sha != "3539a657d81fae31696219a3af43abde6e9d8d254ea97b9211c54f92a1012469"
            or receipt["sha256"] != approved_sha or read_text(receipt["commit"], predictions_path) != approved_text
            or frozen_sha != data["frozen_sha256"] or frozen_sha not in approved_text):
        raise ValueError("Confirmation does not match the approved predictions and discovery freeze")
    frozen = json.loads(frozen_text)
    columns = data["columns"]
    if data["panel"] != "confirmation" or set(columns) != {"column1", "column2"}:
        raise ValueError("Wrong confirmation panel or columns")
    for key, column in columns.items():
        if (not column["checks"]["passed"] or not column["scalars_frozen_from_discovery"]
                or column["scalars"] != frozen[key]["scalars"] or column["r"] != frozen[key]["r"]):
            raise ValueError(f"Confirmation checks or frozen settings differ for {key}")
    counts = {"old_rate": 8192, "target_rate": 8192, "candidate": 16384, "reference": 16384}
    scoring = data["rescoring_check"]
    n = sum(counts.values())
    if any(scoring[k]["responses"] != count or scoring[k]["beyond_0.01"] != 0
           or not 0 <= scoring[k]["max_abs"] <= 0.01 for k, count in counts.items()):
        raise ValueError("Confirmation self-rescoring check failed")
    max_abs = max(scoring[k]["max_abs"] for k in counts)
    shards = data["shards"]
    if set(shards) != {f"confirmation-{pool}-{chunk}" for pool in counts for chunk in range(4)}:
        raise ValueError("Incomplete confirmation shard inventory")
    for files in shards.values():
        if set(files) != {"responses.jsonl", "scores.npz"} or not all(
                re.fullmatch(r"[a-f0-9]{64}", h) for h in files.values()):
            raise ValueError("Incomplete confirmation file digests")

    no_drift, induced = (columns[key]["primary_differences"] for key in ("column1", "column2"))

    def contrasts(results, metric, scale):
        return [results[f"{method}_minus_assigned:{metric}_{scale}"] for method in ("count", "shuffled")]

    def evidence(cells):
        return "; ".join(f"{c['estimate']:+.7g} [{c['ci95'][0]:+.7g}, {c['ci95'][1]:+.7g}]" for c in cells)

    def unresolved(c):
        lo, hi = c["ci95"]
        return lo <= 0 <= hi

    def positive(c):
        return c["estimate"] > 0 and c["ci95"][0] > 0

    raw = contrasts(induced, "batch_error", "unscaled")
    scaled = contrasts(induced, "batch_error", "scaled")
    mean_raw = contrasts(induced, "mean_error_product", "unscaled")
    mean_scaled = contrasts(induced, "mean_error_product", "scaled")
    no_scaled = contrasts(no_drift, "batch_error", "scaled")
    no_raw_count = no_drift["count_minus_assigned:batch_error_unscaled"]
    rankings = collections.defaultdict(list)
    names = {"count": "Count", "snis": "SNIS", "uncorrected": "Uncorrected", "assigned": "Assigned",
             "known_t": "Known t (benchmark)", "difficulty": "Difficulty", "shuffled": "Shuffled"}
    for method, cell in columns["column2"]["methods"].items():
        rankings[cell["batch_error_unscaled"]["estimate"]].append(names[method])
    rank_text = " < ".join(f"{' = '.join(rankings[v])} ({v:.7g})" for v in sorted(rankings))
    rank_held = set(rankings[min(rankings)]) == {"SNIS", "Uncorrected"} and rankings[max(rankings)] == ["Count"]
    rows = [
        ("P1 · Induced drift, raw batch error. Count minus assigned is positive and resolved.",
         positive(raw[0]), evidence(raw[:1])),
        ("P2 · Induced drift, raw batch error. Shuffled minus assigned is positive and resolved.",
         positive(raw[1]), evidence(raw[1:])),
        ("P3 · Induced drift, scaled batch error. Both contrasts are unresolved.",
         all(map(unresolved, scaled)), evidence(scaled)),
        ("P4 · Induced drift, raw batch error. SNIS and Uncorrected tie for lowest, Count is highest.",
         rank_held, rank_text),
        ("P5 · Induced drift, mean-update error. Both contrasts are unresolved before and after scaling.",
         all(map(unresolved, mean_raw + mean_scaled)),
         f"Raw {evidence(mean_raw)}<br>Scaled {evidence(mean_scaled)}"),
        ("P6 · No drift, scaled batch error. Both contrasts are unresolved.",
         all(map(unresolved, no_scaled)), evidence(no_scaled)),
        ("P7 · No drift, raw batch error. Count minus assigned is negative or unresolved.",
         no_raw_count["estimate"] < 0 or unresolved(no_raw_count), evidence([no_raw_count])),
    ]
    lines = ["### Approved confirmation predictions", "",
             f"**{sum(held for _, held, _ in rows)} of {len(rows)} predictions held.** "
             "The protocol defines an unresolved difference as a 95% paired interval containing zero. "
             "A row with both contrasts lists Count minus assigned first, then shuffled minus assigned. "
             f"{source(predictions_path)} · {source(path)}", "",
             "| Approved prediction | Verdict | Confirmation estimate [95% CI] or raw-error ranking |",
             "|---|---|---|"]
    for label, held, values in rows:
        lines.append(f"| {label} | {'Held' if held else 'Failed'} | {values} |")
    lines.extend(["", f"Both algebraic checks passed. Among {n:,} rescored confirmation draws, zero had "
                  f"an absolute log weight above 0.01 (maximum {max_abs:.7g}). The analysis recorded "
                  f"file digests for {len(shards)} shards after verifying their hashes. Its predictions "
                  f"digest and commit match the approved file, and both columns use exactly the discovery "
                  f"scalars and difficulty ratios. {source(path)} · {source(frozen_path)} · "
                  f"{source(predictions_path)} · {source('src/maxrl/mechanism.py')}", ""])
    return lines


def lag_numbers(ref):
    lines = ["## Genuine-lag screen · discovery", "",
             "Change in pass@1 is target minus sampler, in percentage points. For each condition "
             "the median ESS/K uses puzzles with at least one successful sampler draw (K > 0). "
             "Group coverage is the fraction of all nonempty target groups contributed by usable puzzles.",
             "",
             "| Trajectory | Lag | Δ pass@1 (pp) | Median ESS/K | Puzzles with K > 0 | "
             "Nonempty target groups on usable puzzles | Source files |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for folder, name in (("fresh-screen", "Fresh"), ("count-trajectory", "Count trajectory")):
        directory = f"results/genuine-lag/{folder}"
        summary_path = f"{directory}/screen.json"
        puzzle_path = f"{directory}/screen-by-puzzle.csv"
        summary = read_json(ref, summary_path)
        puzzles = read_csv(ref, puzzle_path)
        for condition in sorted(summary["lags"], key=lambda rec: rec["lag"]):
            lag = condition["lag"]
            rows = [r for r in puzzles if int(r["lag"]) == lag]
            if len({r["puzzle_id"] for r in rows}) != len(rows) or len(rows) != 32:
                raise ValueError(f"Expected 32 unique discovery puzzles for {name} lag {lag}")
            nonempty = [r for r in rows if int(r["sampler_successes"]) > 0]
            median_ess = statistics.median(float(r["ess_over_k"]) for r in nonempty)
            delta = statistics.mean(float(r["target_pass1"]) - float(r["sampler_pass1"])
                                    for r in rows)
            denominator = sum(int(r["target_nonempty_groups"]) for r in rows)
            numerator = sum(int(r["target_nonempty_groups"]) for r in rows if r["usable"] == "True")
            if ((numerator, denominator) != (condition["covered_target_groups"],
                                             condition["nonempty_target_groups"])
                    or not math.isclose(delta, condition["direct_pass1_change"], abs_tol=1e-12)):
                raise ValueError(f"Puzzle and summary statistics disagree for {name} lag {lag}")
            lines.append(f"| {name} | {lag} | {100 * delta:+.6f} | {median_ess:.7g} | "
                         f"{len(nonempty)} | {numerator}/{denominator} "
                         f"({100 * numerator / denominator:.2f}%) | "
                         f"{source(summary_path)} · {source(puzzle_path)} |")
    lines.append("")
    return lines




def other_numbers(ref):
    replication = "results/replication"
    comparison_path = f"{replication}/comparison.json"
    protocol_path = f"{replication}/protocol.json"
    authors_path = f"{replication}/authors-step40.json"
    summary_path = f"{replication}/summary.json"
    initial_path = "results/midway/li-initial-20261120T205147052161Z-b29ad6c4d540.json"
    comparison = read_json(ref, comparison_path)
    summary = read_json(ref, summary_path)
    protocol = read_json(ref, protocol_path)
    published = read_json(ref, authors_path)["by_method"]
    initial = read_json(ref, initial_path)["evaluation"]
    labels = {"is": "Capped IS", "is_sc": "Capped IS + score centering"}
    band = protocol["agreement_band_percentage_points"]

    rows = [
        "## Li et al. replication", "",
        "Step-40 completion accuracy on 64 held-out puzzles, eight draws per puzzle and evaluation seed 0. "
        f"The separate untrained reference scored {round(initial['mean_accuracy'] * initial['n_completions'])}"
        f"/{initial['n_completions']} ({100 * initial['mean_accuracy']:.2f}%). Li et al. reported "
        f"{100 * protocol['published_accuracy_fraction']['initial']:.1f}%. {source(initial_path)}", "",
        "| Step-40 method | Published mean | Our mean | Our sample SD (pp) | Our mean − published (pp) | Within ±"
        f"{band:g} pp? |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for method, label in labels.items():
        runs = [item for item in comparison["runs"] if item["method"] == method]
        scores = [item["correct_completions"] / item["total_completions"] for item in runs]
        mean, sd = statistics.mean(scores), statistics.stdev(scores)
        paper_mean = protocol["published_accuracy_fraction"][method]
        delta = 100 * (mean - paper_mean)
        assert math.isclose(mean, summary[method]["mean"])
        assert math.isclose(sd, comparison["methods"][method]["sample_sd_accuracy_fraction"])
        rows.append(f"| {label} | {100 * paper_mean:.1f}% | {100 * mean:.2f}% | "
                    f"{100 * sd:.2f} | {delta:+.2f} | {'Yes' if abs(delta) <= band else 'No'} |")
    rows.extend(["", f"The prespecified agreement band applies to each three-seed mean. "
                 f"The sample SD uses three training seeds and denominator 2. {source(protocol_path)} · {source(comparison_path)}", "",
                 "| Training seed | Li capped IS | Our capped IS | Li centered IS | Our centered IS | Our centering gain (pp) |",
                 "|---:|---:|---:|---:|---:|---:|"])
    gains = summary["is_sc_minus_is"]
    for seed in protocol["seeds"]:
        values = []
        for method in labels:
            paper, = [v["acc_run"] for v in published[method] if v["seed"] == seed]
            run, = [r for r in comparison["runs"] if (r["method"], r["seed"]) == (method, seed)]
            values.extend([f"{100 * paper:.2f}%",
                           f"{100 * run['accuracy_fraction']:.2f}% ({run['correct_completions']}/{run['total_completions']})"])
        gain = 100 * gains["by_seed"][str(seed)]
        rows.append(f"| {seed} | " + " | ".join(values) + f" | {gain:+.2f} |")
    lower, upper = [v * 100 for v in gains["seed_t_interval_95"]]
    rows.extend(["", f"Score centering raised our mean completion accuracy by **{100 * gains['mean']:.2f} percentage points** "
                 f"(paired 95% training-seed t interval {lower:+.2f} to {upper:+.2f} pp). "
                 f"{source(authors_path)} · {source(comparison_path)} · {source(summary_path)}", "",
                 "## Two-prompt toy", "",
                 "Exact enumeration for `rate_large__composition_large`, shared parameters and eight draws per prompt. "
                 "The angle compares the estimator’s expected update with the expected Fresh update. MSE includes both squared bias and sampling variance.", "",
                 "| Estimator | Angle to expected Fresh update (degrees) | MSE |", "|---|---:|---:|"])
    moments_path = "results/toy/moments.csv"
    toy = [r for r in read_csv(ref, moments_path) if r["case"] == "rate_large__composition_large"
           and int(r["n"]) == 8 and r["geometry"] == "shared"]
    for method, label in (("fresh","Fresh"), ("uncorrected","Uncorrected"), ("count","Count"), ("snis","SNIS")):
        record, = [r for r in toy if r["method"] == method]
        cosine = max(-1.0, min(1.0, float(record["cosine"])))
        angle = math.degrees(math.acos(cosine))
        rows.append(f"| {label} | {angle:.2f}° | {float(record['mse']):.5f} |")
    rows.extend(["", f"{source(moments_path)} · {source('docs/toy.md')}", ""])

    log_path = "docs/research-log.md"
    column_path = "results/genuine-lag/count-trajectory/README.md"
    baseline_path = "results/matrix/untrained-test-baseline.json"
    matrix_log, = [s for s in read_text(ref, log_path).splitlines() if s.startswith("- **Matrix worker cost.**")]
    col_log, = [s for s in read_text(ref, column_path).splitlines() if s.startswith("Worker receipts total ")]
    # Extract the two signed-off cost statements from their source paragraphs. A format
    # change that adds/removes a currency value must be reconciled before publication.
    money = r"\$[\d,]+(?:\.\d+)?"
    (attempts, screen, tune, retry, main, test, historical, historical_early,
     historical_main, historical_test, workspace_meter, billed) = re.findall(money, matrix_log)
    fallback, fresh, column_estimate, column_meter, cap, baseline_meter = re.findall(money, col_log)
    costs = comparison["costs"]
    baseline_cost = read_json(ref, baseline_path)["cost"]["estimated_worker_usd"]
    rows.extend([
        "## Compute cost (USD)", "",
        "| Scope | Recorded cost | Included work and accounting basis |", "|---|---:|---|",
        f"| Matrix attempts | {attempts} | Worker estimates for 56 attempts. Screen {screen}, tuning {tune} "
        f"(includes {retry} for the preemption), main {main}, test {test}. |",
        f"| November 30 project-run total | {historical} | Historical cost table. Pilots, screening, tuning and retries "
        f"{historical_early}, main training {historical_main}, final tests {historical_test}. |",
        f"| November 30 two-workspace meter | {workspace_meter} | Total metered across acarmi and aryehcarmi "
        f"in the historical snapshot. The after-credit bill was {billed}. |",
        f"| Column 3 discovery screen | {column_meter} | Metered across the two workspaces. Worker estimates totaled "
        f"{column_estimate} (Fresh {fresh}, Count fallback {fallback}). Spending cap {cap}. |",
        f"| Untrained descriptive test baseline | {baseline_meter} | Separate metered evaluation. "
        f"Worker estimate ${baseline_cost:.4f}. |",
        f"| Li replication, changxig | ${float(costs['all_eight_apps_metered_total']):.2f} | "
        f"${float(costs['gpu_app_metered_total']):.4f} for the six H100 apps plus "
        f"${float(costs['cpu_preparation_metered_total']):.4f} for CPU preparation, metered before credits. "
        f"Six-worker estimate ${float(costs['gpu_worker_estimate_total']):.4f}. |",
        "", "The first three rows overlap. The November 30 project-run total includes matrix work and pilots. "
        "The workspace meter covers both accounts at that snapshot. Each workload’s worker estimate and metered amount "
        "also cover overlapping usage. **Missing from committed sources:** a separate after-credit bill for column 3, the "
        "untrained baseline or Li replication. The Li billing snapshot excludes continuing storage.",
        "", f"{source(log_path)} · {source(column_path)} · {source(baseline_path)} · "
        f"{source(comparison_path)} · {source(f'{replication}/billing.json')}",
    ])
    return rows


def split_numbers(ref, path):
    records = {(r["panel"], r["method"]): r for r in read_csv(ref, path)
               if r["parameter_set"] == "all" and r["scale"] == "raw"}
    lines = [
        "## Full-model error split",
        "",
        "For raw updates over all parameters, the scatter share is the fraction of batch error due to variation "
        "between candidate batches. The error of the average update is measured against each panel’s "
        "mean fresh reference. This descriptive split was added after the results were read. "
        f"{source(path)} · [Split report](../../results/mechanism/full-model/extension/split/README.md)",
        "",
        "| Method | Discovery scatter share | Discovery error of average update | "
        "Confirmation scatter share | Confirmation error of average update |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, label in (("count", "Count"), ("assigned", "Count with each puzzle’s own correction"),
                          ("uncorrected", "Uncorrected")):
        cells = [label]
        for panel in ("discovery", "confirmation"):
            row = records[panel, method]
            cells.extend([f"{float(row['scatter_share']):.2%}", f"{float(row['average_error']):,.2f}"])
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD", help="Git revision providing the input files")
    args = parser.parse_args()
    ref = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{args.ref}^{{commit}}"], cwd=ROOT, text=True
    ).strip()
    sections = [matrix_numbers(ref), mechanism_numbers(ref, "discovery")]
    if has_blob(ref, "results/mechanism/confirmation/summary.json"):
        sections.extend([mechanism_numbers(ref, "confirmation"), confirmation_predictions(ref)])
    sections.extend([lag_numbers(ref), other_numbers(ref)])
    # The panel reports are published separately by report_full_model.py.
    if has_blob(ref, "results/poster/numbers.md"):
        published = read_text(ref, "results/poster/numbers.md")
        for section in re.split(r"(?=^## )", published, flags=re.MULTILINE):
            if section.startswith("## Full-model check · "):
                sections.append(section.rstrip().splitlines())
    split_path = "results/mechanism/full-model/extension/split/split.csv"
    if has_blob(ref, split_path):
        sections.append(split_numbers(ref, split_path))
    lines = ["# Poster numbers", "",
             "Rates are percentages unless the table specifies another unit. Differences between rates are percentage points (pp)."]
    for section in sections:
        lines.extend(["", *section])
    OUTPUT.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
