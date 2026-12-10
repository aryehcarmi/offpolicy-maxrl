"""Isolated Countdown replay and endpoint scoring for the Dec 10 exploratory sweep."""
import argparse
import json
import math
import re
import time
from pathlib import Path

from maxrl.data import Puzzle, digest
from maxrl.estimators import CAP
from maxrl.lag_data import bank_path, load_bank
from maxrl.lag_engine import RunManifest, apply_update
from maxrl.lag_runtime import Worker, check_hashes, checkpoint_hashes, publish, read
from maxrl.model import checkpoint_id, save_policy

REFERENCE = Path(__file__).resolve().parent / "reference"
METHOD = {"Count": "count", "cap2": "count_cap", "SNIS": "snis"}
LABEL = "added Dec 10, exploratory"
PARITY_RTOL = 1e-6


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", value):
        raise ValueError("Invalid run id")
    return value


def existing_input(source_root, output_root, frozen_path):
    relative = Path(frozen_path).relative_to("/countdown")
    staged = output_root / "inputs" / relative
    return staged if staged.exists() else source_root / relative


def verify_parity(receipt):
    ref = read(REFERENCE / "101/reference.json")
    if not receipt or (receipt.get("status"), receipt.get("action"), receipt.get("seed"),
                       receipt.get("candidate_set"), receipt.get("rate"), receipt.get("rule")) != (
                           "complete", "parity", 101, "A", 1e-6, "Count"):
        raise ValueError("The seed-101 Set A parity run has not passed")
    for step in ("1", "32"):
        expected = ref["steps"][step]["requested"]
        result = receipt["parity_checks"][step]
        if result["expected"] != expected or not math.isclose(result["observed"], expected, rel_tol=PARITY_RTOL):
            raise ValueError(f"Reference requested step length did not reproduce at {step}")


def make_worker(req, source, output, out):
    seed = req["seed"]
    pack = REFERENCE / str(seed)
    frozen = read(pack / "manifest.json")
    info = read(pack / "reference.json")
    m = RunManifest(**frozen)
    w = Worker(m, out, "cuda", None)
    w.inputs = {k: existing_input(source, output, v) for k, v in frozen["inputs"].items()}
    w.native_bank_root = source / Path(frozen["inputs"]["bank_root"]).relative_to("/countdown")
    w.inputs.update(source_run=pack / "run.json", parent_validation=pack / "baseline.json",
                    final_panel=REFERENCE / "original-test.json")
    if digest(w.inputs["source_run"]) != info["source_sha256"] or digest(w.inputs["final_panel"]) != info["panel_sha256"]:
        raise ValueError("Staged source record or original test panel checksum differs")
    w.init_task()
    w.parent_id = info["parent_id"]
    w.identity = w.parent_id
    baseline = read(w.inputs["parent_validation"])
    if (baseline["checkpoint_id"], baseline["step"], baseline["source_sampler_id"]) != (w.parent_id, 0, w.sampler_id):
        raise ValueError("Fork and validation baseline identify different sources")
    if w.m.validation_steps.index(32) != 4 or CAP != 2.0:
        raise ValueError("Frozen validation key or capped estimator changed")
    w.lr = req["rate"]
    return w, info


def get_batch(w, output, info, candidate_set, step):
    global_step = w.m.batch_step(step)
    seed = w.m.seed
    if candidate_set == "A":
        bank_relative = Path(w.m.inputs["bank_root"]).relative_to("/countdown")
        roots = (output / "banks/A", output / "inputs" / bank_relative, w.native_bank_root)
        root = None
        for candidate_root in roots:
            batch_dir = bank_path(candidate_root, "candidates", seed, global_step)
            if (batch_dir / "bank.json").is_file() and (batch_dir / "rows.jsonl").is_file():
                root = candidate_root
                break
        if root is None:
            raise FileNotFoundError(f"Archived batch {seed}/{global_step} missing under {roots}")
        identity = w.run_id + "/step-000064"
    else:
        root, identity = output / "banks/B", w.parent_id
    ids = [w.training[i].puzzle_id for i in w.order[global_step]]
    groups = load_bank(root, "candidates", seed, global_step, identity, ids)
    meta = read(bank_path(root, "candidates", seed, global_step) / "bank.json")
    if candidate_set == "A":
        if meta["rows_sha256"] != info["steps"][str(step)]["rows_sha256"]:
            raise ValueError(f"Set A global step {global_step} differs from frozen Count input")
    else:
        expected_pool = f"lag-window-v1/countdown/{seed}/refresh-once/{global_step}/Refresh-once/{identity}"
        if meta["pool"] != expected_pool or meta["rows_sha256"] != w.bank_digests[global_step]:
            raise ValueError(f"Incorrect Refresh-once stream for step {global_step}")
    return groups, meta["rows_sha256"]


def run_training(w, info, req, output, result, publish_volume):
    parity = req["action"] == "parity"
    candidate_set = req["candidate_set"]
    if parity:
        if (req["seed"], candidate_set, req["rule"], w.lr) != (101, "A", "Count", 1e-6):
            raise ValueError("Invalid parity configuration")
    else:
        verify_parity(req.get("parity_receipt"))
    if candidate_set == "B":
        ready = read(output / "banks/B" / str(w.m.seed) / "ready.json")
        w.bank_digests = {r["global_step"]: r["rows_sha256"] for r in ready["steps"]}
        if ((ready["candidate_set"], ready["seed"], ready["parent_id"], ready["responses"]) !=
                ("B", w.m.seed, w.parent_id, 8192) or sorted(w.bank_digests) != list(range(97,129))):
            raise ValueError("Set B receipt does not verify the complete seed")
    initial = w.inputs["parent"]
    check_hashes(initial, info["parent_hashes"])
    if checkpoint_id(initial) != w.parent_id:
        raise ValueError("Incorrect update-96 checkpoint marker")
    if candidate_set == "B":
        w.sampler_id = w.parent_id
    model, tok = w.model_at(initial)
    checks = {}
    for step in range(1, 33):
        w.beat("replay", next_step=step)
        groups, sha = get_batch(w, output, info, candidate_set, step)
        stats = apply_update(model, groups, [(METHOD[req["rule"]], 1.0)] * len(groups), w.lr)
        stats.update(step=step, global_step=96+step, rows_sha256=sha)
        publish(w.out / "metrics" / f"{step:06}.json", stats)
        w.totals["responses"] += sum(map(len, groups))
        w.totals["optimizer_uses"] += sum(map(len, groups))
        w.totals["tokens"] += sum(sum(row.response_mask) for group in groups for row in group)
        w.step = step
        w.last = stats
        if parity and step in (1, 32):
            expected = info["steps"][str(step)]["requested"]
            observed = stats["requested_displacement"]
            checks[str(step)] = {"expected": expected, "observed": observed}
            result["parity_checks"] = checks
            if not math.isclose(observed, expected, rel_tol=PARITY_RTOL):
                raise ArithmeticError(f"Seed 101 parity at step {step}: expected {expected}, observed {observed}")
        if step % 8 == 0:
            publish_volume()
    result.update(updates=32, optimizer_uses=w.totals["optimizer_uses"])
    if parity:
        return
    w.identity = f"dec10-overnight/{req['id']}/step-000032"
    checkpoint = w.out / "checkpoint"
    save_policy(model, tok, checkpoint, w.identity)
    hashes = checkpoint_hashes(checkpoint)
    publish(w.out / "checkpoint-sha256.json", hashes)
    result.update(checkpoint_id=w.identity)
    publish_volume()
    w.evaluate(model, tok, 32, "validation")
    endpoint = read(w.out / "validation/000032.json")
    set_metrics(result, endpoint, "validation", w.identity)


def set_metrics(result, score, panel, identity):
    n = 1024 if panel == "validation" else 4096
    if score["checkpoint_id"] != identity or score["evaluation_responses"] != n:
        raise ValueError("Evaluation output has wrong checkpoint or draw count")
    result.update(pass1=score["pass1"], pass8=score["pass8"], panel=panel,
                  generated_responses=score["evaluation_responses"],
                  generated_tokens=score["evaluation_tokens"])
    if not all(math.isfinite(result[k]) and 0 <= result[k] <= 1 for k in ("pass1", "pass8")):
        raise FloatingPointError("Nonfinite or out-of-range evaluation")
    if result["pass1"] == 0:
        result.update(status="numerical_failure", failure="zero pass@1")


def run_score(w, info, req, source, output, result):
    baseline = req.get("baseline_arm")
    if baseline:
        if req["action"] != "fresh-panel" or baseline not in ("C", "F32"):
            raise ValueError("A frozen baseline can only be rescored on the new panel")
        completion = info["baselines"][baseline]
        prefix = f"/countdown/lag-window-v1/jobs/cd-{w.m.seed}-{baseline}"
        checkpoint = existing_input(source, output, prefix + "/" + completion["checkpoint"])
        w.identity = completion["checkpoint_id"]
    else:
        training_id = safe_id(req["training_id"])
        policy_id = safe_id(req["policy_attempt"])
        if req.get("mirrored"):
            train = output / "score-inputs" / training_id
            attested = read(train / "mirror.json")
            if attested["checkpoint_id"] != req["checkpoint_id"] or attested["parent"] != training_id:
                raise ValueError("Mirrored result binding differs")
            checkpoint = train / "checkpoint"
        else:
            train = output / "runs" / training_id
            checkpoint = train / "checkpoint"
            if not checkpoint.is_dir():
                checkpoint = output / "runs" / policy_id / "checkpoint"
        prior = read(train / "result.json")
        if prior.get("status") != "complete" or prior["action"] != "train" or any(
                prior[k] != req[k] for k in ("seed", "candidate_set", "rule", "rate")):
            raise ValueError("Checkpoint parent is incomplete or belongs to another configuration")
        if prior.get("original_training_attempt", training_id) != policy_id:
            raise ValueError("Validator and training checkpoint owners differ")
        w.identity = prior["checkpoint_id"]
    if baseline and req.get("mirrored"):
        imported = output / "score-inputs" / safe_id(f"cd-{w.m.seed}-{baseline}")
        if read(imported / "mirror.json")["checkpoint_id"] != req["checkpoint_id"]:
            raise ValueError("Mirrored control differs")
        checkpoint = imported / "checkpoint"
    if w.identity != req["checkpoint_id"]:
        raise ValueError("Checkpoint identity differs from the dispatch binding")
    if digest(checkpoint.parent / "checkpoint-sha256.json") != req["checkpoint_manifest_sha256"]:
        raise ValueError("Weight digest manifest differs from the source binding")
    check_hashes(checkpoint, read(checkpoint.parent / "checkpoint-sha256.json"))
    if checkpoint_id(checkpoint) != w.identity:
        raise ValueError("Endpoint marker differs from training receipt")
    if req["action"] == "fresh-panel":
        p = REFERENCE / "untouched-panel.json"
        panel = read(p)
        rows = [Puzzle(**row) for row in panel["puzzles"]]
        if len({p.puzzle_id for p in rows}) != 256 or {p.puzzle_id for p in rows} & {p.puzzle_id for p in w.test}:
            raise ValueError("New panel overlaps the first test or contains duplicate puzzles")
        w.test = rows
    else:
        p = REFERENCE / "original-test.json"
    if req.get("retry_of"):
        from saved_test_batches import restore_before_evaluation
        restored = restore_before_evaluation(req, output, REFERENCE)
        result.update(reused_test_puzzles=8 * len(restored), reused_test_batches_sha256=restored)
    model, tok = w.model_at(checkpoint)
    if req["candidate_set"] == "B" and not baseline:
        w.sampler_id = w.parent_id
    w.step = 32
    w.evaluate(model, tok, 32, "test")
    result.update(checkpoint_id=w.identity, panel_sha256=digest(p), baseline_arm=baseline)
    set_metrics(result, read(w.out / "sealed/test.json"), req["action"], w.identity)


def run_job(request, source_root, output_root, commit=None):
    req = request
    start = time.monotonic()
    output = Path(output_root)
    out = output / "runs" / safe_id(req["id"])
    baseline = req.get("baseline_arm")
    if req["seed"] not in range(101, 106):
        raise ValueError("Unsupported Countdown seed")
    if baseline:
        expected = {"C": ("C", 1e-6), "F32": ("Fresh", 9e-6)}.get(baseline)
        if (req["rule"], req["rate"]) != expected or req["candidate_set"] != "control" or req["action"] != "fresh-panel":
            raise ValueError("Incorrect frozen baseline binding")
    elif req["candidate_set"] not in ("A", "B") or req["rule"] not in METHOD or req["rate"] not in (1e-6, 3e-6, 9e-6):
        raise ValueError("Unsupported Countdown configuration")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "replay-started.json").open("x") as f:
        json.dump(req, f, allow_nan=False, sort_keys=True)
    flush = commit or (lambda: None)
    result = {k: req[k] for k in ("id", "seed", "action", "candidate_set", "rule", "rate")}
    result.update(label=LABEL, generated_responses=0, status="complete")
    try:
        w, info = make_worker(req, Path(source_root), output, out)
        if req["action"] in ("parity", "train"):
            run_training(w, info, req, output, result, flush)
        elif req["action"] in ("test", "fresh-panel"):
            run_score(w, info, req, Path(source_root), output, result)
        else:
            raise ValueError("Unsupported action")
    except Exception as exc:
        status = "numerical_failure" if isinstance(exc, FloatingPointError) else "failed"
        result.update(status=status, failure_type=type(exc).__name__, failure=str(exc))
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - start
        publish(out / "result.json", result)
        flush()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--request", type=Path, required=True)
    p.add_argument("--source-root", type=Path, default=Path("/countdown"))
    p.add_argument("--output-root", type=Path, default=Path("/overnight"))
    args = p.parse_args()
    result = run_job(read(args.request), args.source_root, args.output_root)
    print(json.dumps(result, allow_nan=False), flush=True)
