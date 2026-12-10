"""Exact constrained-policy solve mass over all value assignments of validation triples."""
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
from statistics import fmean


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def assigned_puzzles(panel):
    from maxrl.lag_sort import SortPuzzle

    return [SortPuzzle(assignment) for puzzle in panel for assignment in itertools.permutations(sorted(puzzle.numbers))]


def rescore(model, tokenizer, panel, batch_size=8):
    import torch
    from maxrl.lag_sort import LABELS, _path_scores, _prefix, label_tokens

    choices = label_tokens(tokenizer, 3)
    assignments = assigned_puzzles(panel)
    values = []
    with torch.inference_mode():
        for start in range(0, len(assignments), batch_size):
            prompts, paths = [], []
            for puzzle in assignments[start:start + batch_size]:
                prefix = _prefix(tokenizer, puzzle, choices)
                for solution in puzzle.solutions:
                    prompts.append(prefix)
                    paths.append([choices[LABELS.index(ch)] for ch in solution])
            mass = _path_scores(model, prompts, paths, choices).exp().reshape(-1, 2).sum(dim=1).tolist()
            if any(not math.isfinite(p) or not 0 <= p <= 1 + 1e-12 for p in mass):
                raise ValueError("Invalid exact solve mass")
            values.extend(min(1., p) for p in mass)
    return [dict(puzzle_id=puzzle.puzzle_id, sorted_values=sorted(puzzle.numbers),
                 probabilities=values[6*i:6*i+6]) for i, puzzle in enumerate(panel)]


def evaluate(root, job, manifest, inventory_sha):
    from maxrl.lag_data import stable_json
    from maxrl.lag_engine import RunManifest
    from maxrl.lag_runtime import check_hashes
    from maxrl.lag_sort import make_splits
    from maxrl.model import checkpoint_id, load_policy

    def read(path):
        return json.loads(path.read_bytes())

    m = RunManifest(**manifest)
    if m.task != "sorting" or m.seed not in range(201, 206) or job != f"sort-{m.seed}-{m.arm}":
        raise ValueError("Expected a main Sorting manifest")
    path = root / "jobs" / job
    if read(path / "manifest.json") != manifest:
        raise ValueError(f"Wrong training manifest for {job}")
    identity = f"lag-window-v1/{m.key}/step-000064"
    complete = read(path / "complete.json")
    if (complete["manifest_key"], complete["step"], complete["checkpoint_id"], complete["checkpoint"]) != (
            m.key, 64, identity, "steps/000064/checkpoint"):
        raise ValueError(f"Wrong final checkpoint receipt for {job}")
    ckpt = path / "steps/000064/checkpoint"
    inventory = read(ckpt.parent / "checkpoint-sha256.json")
    if digest_json(inventory) != inventory_sha or checkpoint_id(ckpt) != identity:
        raise ValueError(f"Checkpoint identity or inventory changed for {job}")
    check_hashes(ckpt, inventory)
    panel = make_splits(3)["validation"]
    calibration = read(root / "jobs/sort-calibrate/calibration.json")
    panel_hash = hashlib.sha256(stable_json([p.numbers for p in panel])).hexdigest()
    if len(panel) != 128 or calibration["length"] != 3 or panel_hash != calibration["split_sha256"]["validation"]:
        raise ValueError("Reconstructed validation panel differs from training")
    model, tokenizer = load_policy(ckpt, device="cuda")
    rows = rescore(model, tokenizer, panel)
    return dict(job=job, seed=m.seed, arm=m.arm, update=64, checkpoint_id=identity,
                checkpoint_inventory_sha256=inventory_sha, validation_panel_sha256=panel_hash,
                assignments=6 * len(rows), mean_exact_solve_probability=fmean(p for r in rows for p in r["probabilities"]),
                rows=rows)


if __name__ == "__main__":
    args = json.load(sys.stdin)
    print(json.dumps(evaluate(Path("/countdown/lag-window-v1"), **args), allow_nan=False))
