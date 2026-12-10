"""Apply the released relabeling evaluator and score a prespecified unused 256-triple panel."""
import argparse
import hashlib
import itertools
import json
import math
import random
import time
from pathlib import Path
from statistics import fmean

from frozen_permutations import rescore
from maxrl.lag_data import stable_json
from maxrl.lag_runtime import check_hashes, publish, read
from maxrl.lag_sort import SortPuzzle, exact_probability, make_splits
from maxrl.model import checkpoint_id, load_policy
from maxrl.rollout import stream_seed
from sort_worker import LABEL, verify_source, train

# Absolute probability tolerance, fixed before any rebuilt control has been run.
# This equals 0.01 percentage point on each metric, for every saved panel.
BASELINE_TOLERANCE = 0.0001
PANEL = Path(__file__).with_name("untouched-panel.json")
KEY = "dec10-exploratory-sorting-confirmation-v1"


def fresh_panel():
    splits = make_splits(3)
    seen = {p.puzzle_id for panel in splits.values() for p in panel}
    rng = random.Random(stream_seed(62352, KEY))
    panel = []
    while len(panel) < 256:
        p = SortPuzzle(tuple(rng.sample(range(10, 100), 3)))
        if p.puzzle_id not in seen:
            panel.append(p)
            seen.add(p.puzzle_id)
    return panel


def summarize(values):
    return {"pass1": fmean(values), "pass8": fmean(-math.expm1(8 * math.log1p(-p)) if p < 1 else 1. for p in values)}


def confirm(request, out):
    verify_source()
    start = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Confirmation attempt directory already contains files")
    # parent is either a new training attempt or the read-only frozen sorting job.
    baseline = request.get("baseline_replay", False)
    reference_check = None
    if baseline:
        arm, seed = request["arm"], int(request["seed"])
        if arm not in {"C", "Fresh"} or seed not in range(201, 206):
            raise ValueError("Unregistered sorting baseline")
        parent = out / "reconstructed-control"
        default_rate = {"C": 1e-6, "Fresh": 1e-4}[arm]
        rate = float(request.get("rate", default_rate))
        low_fresh = arm=="Fresh" and rate==1e-6 and seed in (201,202,203)
        if rate != default_rate and not low_fresh:
            raise ValueError("No released matching seed and rate for this baseline reconstruction")
        source_job = f"sort-{seed}-{arm}" + ("-1e-6" if low_fresh else "")
        ref = read(Path(__file__).with_name("control-reference.json"))[source_job]
        rebuilt = train(dict(seed=seed,arm=arm,rate=rate,refresh=0), parent)
        expected = {**ref["validation"], "test":ref["test"]}
        actual = {**rebuilt["validation_by_update"], "test":rebuilt["test"]}
        differences = {
            k:{m:abs(actual[k][m]-v) for m,v in val.items()} for k,val in expected.items()
        }
        max_diff = max(x for panel in differences.values() for x in panel.values())
        reference_check = dict(status="matched" if max_diff <= BASELINE_TOLERANCE else "mismatched",
                               tolerance=BASELINE_TOLERANCE, max_absolute_difference=max_diff,
                               differences=differences, original_test_sha256=ref["test_sha256"])
        publish(out / "control-reconstruction-check.json", reference_check)
        if reference_check["status"] != "matched":
            raise ValueError("Rebuilt control failed its frozen panel comparison; do not use it for pairing")
    else:
        parent = Path(request["parent"])
    bound = read(parent / "complete.json")
    if bound["step"] != 64 or bound["checkpoint"] != "steps/000064/checkpoint":
        raise ValueError("Expected final update-64 checkpoint")
    ckpt = parent / bound["checkpoint"]
    inventory_path = ckpt.parent / "checkpoint-sha256.json"
    inventory = read(inventory_path)
    if bound["checkpoint_id"] != checkpoint_id(ckpt):
        raise ValueError("Final checkpoint identity differs from its receipt")
    if request.get("checkpoint_id", bound["checkpoint_id"]) != bound["checkpoint_id"]:
        raise ValueError("Requested checkpoint identity differs from its receipt")
    external_hash = request.get("inventory_sha256")
    if external_hash and hashlib.sha256(stable_json(inventory)).hexdigest() != external_hash:
        raise ValueError("Checkpoint inventory differs from independently specified digest")
    check_hashes(ckpt, inventory)
    validation = make_splits(3)["validation"]
    unused = fresh_panel()
    panel_bytes = stable_json([p.numbers for p in unused])
    if panel_bytes != PANEL.read_bytes():
        raise ValueError("Untouched panel differs from fixed overnight panel")
    model, tok = load_policy(ckpt, device="cuda")
    permutations = rescore(model, tok, validation)
    classes = ["".join(map(str, perm)) for perm in itertools.permutations((0, 1, 2))]
    by_perm = {key: summarize([r["probabilities"][i] for r in permutations]) for i, key in enumerate(classes)}
    rows = [dict(puzzle_id=p.puzzle_id, numbers=p.numbers, pass1=float(exact_probability(model,tok,p))) for p in unused]
    result = dict(label=LABEL, seed=request["seed"], arm=request["arm"],
                  checkpoint_id=bound["checkpoint_id"], inventory_sha256=hashlib.sha256(stable_json(inventory)).hexdigest(),
                  validation_permutations=by_perm, untouched=summarize([r["pass1"] for r in rows]),
                  panel_sha256=hashlib.sha256(panel_bytes).hexdigest(),
                  elapsed_seconds=time.monotonic()-start, generated_responses=rebuilt["generated_responses"] if baseline else 0,
                  evaluation_origin="reconstructed baseline" if baseline else "retained checkpoint",
                  frozen_panel_check=reference_check,
                  source_job=source_job if baseline else None, rate=request.get("rate"))
    publish(out / "validation-permutations.json", permutations)
    publish(out / "untouched-results.json", rows)
    publish(out / "result.json", result)
    publish(out / "complete.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--request", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(confirm(read(args.request), args.out)))
