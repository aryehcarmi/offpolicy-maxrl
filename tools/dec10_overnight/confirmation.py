"""Recompute the 15 human-evaluable Countdown endpoints from individual correctness bits."""

import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

from sweep import csv_out, load, read_csv


METHODS = {"cap2": "Capped Count (cap 2)", "C": "Tuned Count", "Fresh": "Fresh"}
SEEDS = (101, 102, 103, 104, 105)
DRAW_COUNT = 16
PANEL_SIZE = 256
T95_DF4 = 2.7764451051977987


def verify_close(value, recorded, source):
    if not math.isclose(value, recorded, rel_tol=0.0, abs_tol=2e-12):
        raise ValueError(f"Computed {value} but {source} records {recorded}")


def from_bits(bits):
    if len(bits) != DRAW_COUNT or set(bits) - {"0", "1"}:
        raise ValueError(f"Expected 16 binary draw outcomes, got {bits!r}")
    successes = bits.count("1")
    # At least one success among 8 draws sampled without replacement from the 16.
    pass8 = 1 - math.comb(DRAW_COUNT - successes, 8) / math.comb(DRAW_COUNT, 8)
    return successes / DRAW_COUNT, pass8


def score_attempt(puzzle_ids, records, endpoint, attempt_id):
    rows = endpoint["rows"]
    if ([r["puzzle_id"] for r in rows] != puzzle_ids or len(records) != len(rows)
            or len({r["puzzle_id"] for r in records}) != PANEL_SIZE):
        raise ValueError(f"Unexpected puzzle panel in {attempt_id}")
    bits_by_id = {row["puzzle_id"]: row["draw_outcomes_0_to_15"] for row in records}
    values = []
    for row in rows:
        pair = from_bits(bits_by_id[row["puzzle_id"]])
        for score, metric in zip(pair, ("pass1", "pass8"), strict=True):
            verify_close(score, row[metric], f"{attempt_id}/{row['puzzle_id']}/{metric}")
        values.append(pair)
    means = tuple(fmean(scores) for scores in zip(*values))
    for metric, mean in zip(("pass1", "pass8"), means, strict=True):
        verify_close(mean, endpoint[metric], f"{attempt_id}/{metric}")
    return means


def difference_table(scores):
    candidate = METHODS["cap2"]
    rows = []
    for comparator, role in ((METHODS["C"], "primary confirmation criterion"),
                             (METHODS["Fresh"], "Fresh comparison")):
        paired = [scores[seed, candidate] - scores[seed, comparator] for seed in SEEDS]
        mean = fmean(paired)
        margin = T95_DF4 * stdev(paired) / math.sqrt(len(SEEDS))
        # All reported seed-level pass@1 percentages are exact dyadic fractions.
        def number(v):
            return f"{v:.12f}".rstrip("0").rstrip(".")
        rows.append(dict(method=candidate, comparator=comparator, comparison_role=role,
                         metric="pass@1", seed_count=len(SEEDS),
                         method_mean_pct=number(fmean(scores[s, candidate] for s in SEEDS)),
                         comparator_mean_pct=number(fmean(scores[s, comparator] for s in SEEDS)),
                         difference_points=number(mean), ci95_lower_points=number(mean - margin),
                         ci95_upper_points=number(mean + margin),
                         interval_method="two-sided paired t across training seeds, df=4",
                         **{f"seed_{seed}_difference_points": number(v) for seed, v in zip(SEEDS, paired)}))
    return rows


def build(root, out, attempts):
    panel_file = root / "references/countdown/untouched-panel.json"
    panel_hash = hashlib.sha256(panel_file.read_bytes()).hexdigest()
    puzzle_ids = [r["puzzle_id"] for r in load(panel_file)["puzzles"]]
    if len(puzzle_ids) != PANEL_SIZE or len(set(puzzle_ids)) != PANEL_SIZE:
        raise ValueError("Incomplete or duplicate Countdown panel")

    records = defaultdict(list)
    for row in read_csv(root / "report/confirmation-draw-outcomes.csv"):
        records[int(row["seed"]), row["method"], row["official_attempt"]].append(row)

    successes = {}
    attempt_counts = defaultdict(int)
    for attempt in attempts:
        req = attempt["request"]
        if req["task"] != "countdown" or req["action"] != "fresh-panel":
            continue
        pair = (int(req["seed"]), req["rule"])
        attempt_counts[pair] += 1
        if attempt["state"] == "complete":
            if pair in successes:
                raise ValueError(f"Multiple successful confirmation attempts for {pair}")
            successes[pair] = attempt
    if set(successes) != {(s, r) for s in SEEDS for r in METHODS}:
        raise ValueError("Expected exactly three completed methods for each of the five seeds")

    scores, endpoints, status_rows = {}, [], []
    for seed in SEEDS:
        for rule, method in METHODS.items():
            attempt = successes[seed, rule]
            req = attempt["request"]
            result = attempt["record"]["result"]
            ident = req["id"]
            workspace = attempt["workspace"]
            worker_path = Path("collected") / workspace / "receipts" / ident / "worker.json"
            test_path = Path("collected") / workspace / "runs" / ident / "sealed/test.json"
            endpoint = load(root / test_path)
            receipt = load(root / worker_path)
            if result["panel_sha256"] != panel_hash or result["checkpoint_id"] != endpoint["checkpoint_id"]:
                raise ValueError(f"Panel or checkpoint binding differs for {ident}")
            if endpoint["evaluation_responses"] != PANEL_SIZE * DRAW_COUNT:
                raise ValueError(f"Incomplete response count for {ident}")
            means = score_attempt(puzzle_ids, records.pop((seed, method, ident)), endpoint, ident)
            for metric, mean in zip(("pass1", "pass8"), means, strict=True):
                verify_close(mean, result[metric], f"{ident} attempt receipt")
                verify_close(mean, receipt["result"][metric], f"{ident} worker receipt")
            p1, p8 = (100 * v for v in means)
            scores[seed, method] = p1
            endpoints.append(dict(seed=seed, method=method, rule=rule, learning_rate=req["rate"],
                                  candidate_set=req["candidate_set"], puzzles=PANEL_SIZE, draws_per_puzzle=DRAW_COUNT,
                                  pass_at_1_pct=f"{p1:.12f}", pass_at_8_pct=f"{p8:.12f}",
                                  panel_sha256=panel_hash, checkpoint_id=result["checkpoint_id"],
                                  successful_attempt=ident, attempt_record=f"attempts/{ident}.json",
                                  worker_receipt=worker_path.as_posix(), per_puzzle_endpoint=test_path.as_posix()))
            status_rows.append(dict(seed=seed, arm=method.replace(" (cap 2)", ""), status="complete",
                                    attempts_recorded=attempt_counts[seed, rule], latest_attempt=ident,
                                    latest_attempt_status=attempt["state"], workspace=workspace,
                                    completed_responses=endpoint["evaluation_responses"],
                                    pass1_percent=100 * result["pass1"], pass8_percent=100 * result["pass8"],
                                    panel_sha256=panel_hash))
    if records:
        raise ValueError("Unexpected draws for a method, seed, or attempt outside the confirmation cohort")
    comparisons = difference_table(scores)
    for name, rows in (("final-confirmation-endpoints", endpoints),
                       ("final-confirmation-comparisons", comparisons),
                       ("countdown-confirmation-by-seed", status_rows)):
        csv_out(out / f"{name}.csv", rows, list(rows[0]))
