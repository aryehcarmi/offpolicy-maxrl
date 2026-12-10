"""Rebuild the December 10 exploratory score tables from released evidence, offline."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import fmean

from confirmation import build as build_countdown
from confirmation import verify_close
from sweep import METRICS, csv_out, load, summarize


REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "results/lag-window-dec10-exploratory"
FROZEN = REPO / "results/lag-window"
PERMUTATIONS = tuple("".join(p) for p in itertools.permutations("012"))


def sorting_scores(probabilities):
    if not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities):
        raise ValueError("Invalid exact sorting probability")
    return {
        "pass1": fmean(probabilities),
        "pass8": fmean(-math.expm1(8 * math.log1p(-p)) if p < 1 else 1.0 for p in probabilities),
    }


def check_scores(observed, expected, source):
    for metric in METRICS:
        verify_close(observed[metric], expected[metric], f"{source}/{metric}")


def percentage_row(base, scores, **values):
    return {**base, **values, "pass1_percent": scores["pass1"] * 100, "pass8_percent": scores["pass8"] * 100}


def sorting_tables(root, out, attempts):
    curves, confirmations = [], []
    panel = root / "references/sorting-untouched-panel.json"
    panel_hash = hashlib.sha256(panel.read_bytes()).hexdigest()
    panel_numbers = load(panel)
    for attempt in attempts:
        req = attempt["request"]
        if attempt["state"] != "complete" or req["task"] != "sorting":
            continue
        record = attempt["record"]["result"]
        ident = req["id"]
        path = root / "collected" / attempt["workspace"] / "runs" / ident
        base = dict(attempt=ident, seed=req["seed"], candidate_set=req["candidate_set"],
                    arm=req["arm"], rate=req["rate"], refresh=req["refresh"])
        if req["action"] == "train":
            exports = sorted((path / "validation").glob("*.json"))
            scheduled = set(map(int, record["validation_by_update"]))
            if scheduled != {int(p.stem) for p in exports}:
                raise ValueError(f"Validation exports disagree with the completed updates in {ident}")
            for file in exports:
                step = int(file.stem)
                evaluation = load(file)
                if (evaluation["step"] != step or len(evaluation["rows"]) != 128
                        or len({r["puzzle_id"] for r in evaluation["rows"]}) != 128):
                    raise ValueError(f"Incomplete sorting validation for {ident} at {step}")
                computed = sorting_scores([puzzle["pass1"] for puzzle in evaluation["rows"]])
                check_scores(computed, evaluation, file.name)
                check_scores(computed, record["validation_by_update"][str(step)], ident)
                curves.append(percentage_row(base, evaluation, update=step))
        elif req["action"] == "confirm":
            untouched = load(path / "untouched-results.json")
            if (record["panel_sha256"] != panel_hash
                    or [row["numbers"] for row in untouched] != panel_numbers):
                raise ValueError(f"Unexpected independent sorting panel for {ident}")
            computed = sorting_scores([row["pass1"] for row in untouched])
            check_scores(computed, record["untouched"], ident)
            # expm1 differs by a few ulps across libm implementations. Keep the
            # producing worker's representation after checking the per-puzzle rebuild.
            confirmations.append(percentage_row(base, record["untouched"], panel="untouched"))
            perm_rows = load(path / "validation-permutations.json")
            if len(perm_rows) != 128 or len({r["puzzle_id"] for r in perm_rows}) != 128:
                raise ValueError(f"Unexpected relabeling validation size for {ident}")
            for idx, perm in enumerate(PERMUTATIONS):
                computed = sorting_scores([row["probabilities"][idx] for row in perm_rows])
                check_scores(computed, record["validation_permutations"][perm], f"{ident}/{perm}")
                stored = record["validation_permutations"][perm]
                confirmations.append(percentage_row(base, stored, panel=f"validation permutation {perm}"))
    for name, rows in (("sorting-validation-by-update", curves), ("sorting-confirmations-by-seed", confirmations)):
        csv_out(out / f"{name}.csv", rows, list(rows[0]))


def seed_endpoints(configurations, out):
    rows = []
    for config in configurations:
        base = {k: config[k] for k in ("priority", "task", "candidate_set", "arm", "rate", "refresh")}
        for panel in ("validation", "test"):
            for seed, scores in sorted(config[panel]["per_seed"].items()):
                rows.append(percentage_row(base, scores, panel=panel, seed=seed))
    csv_out(out / "seed-level-endpoints.csv", rows, list(rows[0]))


def rebuild(root, out, frozen):
    attempts = [load(file) for file in sorted((root / "attempts").glob("*.json"))]
    if not attempts:
        raise FileNotFoundError(f"No released attempt records under {root / 'attempts'}")
    configurations, decisions = summarize(root, out, frozen)
    if decisions["binding_issues"]:
        raise ValueError(f"Unmatched training and scoring receipts: {decisions['binding_issues']}")
    sorting_tables(root, out, attempts)
    seed_endpoints(configurations, out)
    build_countdown(root, out, attempts)
    for name, value in (("configurations", configurations), ("decisions", decisions)):
        (out / f"{name}.json").write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    rows = [dict(id=a["request"]["id"], slot=a["slot"], state=a["state"], workspace=a["workspace"],
                 seconds=a.get("record", {}).get("gpu_seconds"), estimated_usd=a.get("estimated_usd"),
                 reason=a.get("reason", "")) for a in attempts]
    csv_out(out / "attempts.csv", rows, list(rows[0]))
    return configurations, decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA, help="December 10 release directory.")
    parser.add_argument("--out", type=Path, help="Output directory. Defaults to report/ in the release.")
    parser.add_argument("--frozen", type=Path, default=FROZEN, help="Frozen December 9 endpoint directory.")
    args = parser.parse_args()
    rebuild(args.root, args.out or args.root / "report", args.frozen)
