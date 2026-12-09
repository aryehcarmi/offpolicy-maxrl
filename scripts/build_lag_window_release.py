"""Rebuild the Countdown and sorting endpoints, paired comparisons and validation curves."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results" / "lag-window"
ARMS = {
    "countdown": ("C", "M-match", "S-match", "F32", "R2", "Refresh-once"),
    "sorting": ("C", "Fresh", "SNIS", "M-match", "Oracle-match", "Oracle-shuffle", "Fresh-1e-6"),
}
PAIRS = {
    "countdown": (("M-match", "C"), ("M-match", "S-match"), ("F32", "C"),
                  ("R2", "C"), ("Refresh-once", "C")),
    "sorting": (("M-match", "C"), ("Oracle-match", "C"), ("Oracle-match", "Oracle-shuffle"),
                ("M-match", "Oracle-match"), ("SNIS", "C"), ("Fresh", "C"),
                ("Fresh-1e-6", "C"), ("M-match", "Fresh-1e-6"),
                ("Oracle-match", "Fresh-1e-6"), ("Fresh", "Fresh-1e-6")),
}
SEEDS = {"countdown": range(101, 106), "sorting": range(201, 206)}
EXPLORATORY_SEEDS = range(201, 204)
METRICS = {"pass@1": "pass1", "pass@8": "pass8"}
T975 = {2: 4.302652729696142, 4: 2.7764451051977987}
BOOTSTRAP_SEED = 62352
BOOTSTRAP_DRAWS = 10_000


def cohort(*arms):
    if "Fresh-1e-6" in arms:
        return "added Dec 7, exploratory"
    if "Refresh-once" in arms:
        return "added Dec 8"
    return "frozen comparison"


def read_endpoint(path, expected_step, n_puzzles):
    raw = path.read_bytes()
    result = json.loads(raw)
    points = sorted(result["rows"], key=lambda row: row["puzzle_id"])
    panel = tuple((row["puzzle_id"], row["size"]) for row in points)
    if len(panel) != n_puzzles or len({puzzle for puzzle, _ in panel}) != n_puzzles:
        raise ValueError(f"{path}: incomplete or duplicate puzzle IDs")
    # Update zero evaluates the parent checkpoint (Countdown) or the base model (sorting).
    checkpoint = result["checkpoint_id"]
    if result["step"] != expected_step or not checkpoint:
        raise ValueError(f"{path}: wrong checkpoint step")
    if expected_step > 0 and not checkpoint.endswith(f"/step-{expected_step:06d}"):
        raise ValueError(f"{path}: checkpoint ID disagrees with the recorded update")
    values = {}
    for metric in METRICS.values():
        scores = np.array([row[metric] for row in points], dtype=np.float64)
        if not np.all((0 <= scores) & (scores <= 1)):
            raise ValueError(f"{path}: invalid per-puzzle {metric}")
        if not math.isclose(float(scores.mean()), result[metric], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"{path}: inconsistent aggregate {metric}")
        values[metric] = scores
    return result, panel, values, hashlib.sha256(raw).hexdigest()


def read_split(root, split):
    index, panels, scores, checkpoints = [], {}, {}, {}
    n_puzzles = 256 if split == "test" else 128
    for task, arms in ARMS.items():
        prefix = "cd" if task == "countdown" else "sort"
        for seed in SEEDS[task]:
            for arm in arms:
                if arm == "Fresh-1e-6" and seed not in EXPLORATORY_SEEDS:
                    continue
                job = f"{prefix}-{seed}-{arm}"
                step = 64 if task == "sorting" or arm == "R2" else 32
                filename = "test.json" if split == "test" else f"validation/{step:06d}.json"
                path = root / task / job / filename
                result, panel, values, digest = read_endpoint(path, step, n_puzzles)
                if panel != panels.setdefault(task, panel):
                    raise ValueError(f"{job}: {split} puzzle IDs or sizes differ across runs")
                key = (task, seed, arm)
                scores[key] = values
                checkpoints[key] = result["checkpoint_id"]
                recovered = (job, split) == ("cd-105-R2", "test")
                index.append({
                    "task": task, "job": job, "seed": seed, "arm": arm, "cohort": cohort(arm), "update": step,
                    f"{split}_puzzles": n_puzzles, f"{split}_pass1": result["pass1"], f"{split}_pass8": result["pass8"],
                    "checkpoint_id": checkpoints[key], "evaluation_origin": "evaluation-only recovery" if recovered else "original",
                    "sha256": digest, "path": path.relative_to(root).as_posix(),
                })
    return index, panels, scores, checkpoints


def validation_curves(root, endpoints, panels):
    rows = []
    for endpoint in endpoints:
        directory = (root / endpoint["path"]).parent
        final_step = endpoint["update"]
        paths = sorted(directory.glob("*.json"))
        expected = range(0, final_step + 1, final_step // 4)
        if [path.name for path in paths] != [f"{step:06d}.json" for step in expected]:
            raise ValueError(f"{directory}: validation exports differ from the five scheduled updates")
        for step, path in zip(expected, paths):
            record, panel, _, digest = read_endpoint(path, step, endpoint["validation_puzzles"])
            if panel != panels[endpoint["task"]]:
                raise ValueError(f"{path}: wrong validation panel")
            rows.append({
                **endpoint, "update": step, "validation_pass1": record["pass1"], "validation_pass8": record["pass8"],
                "checkpoint_id": record["checkpoint_id"], "sha256": digest, "path": path.relative_to(root).as_posix(),
                "training_responses": record["responses"], "training_tokens": record["tokens"],
            })
    return rows


def puzzle_interval(puzzle_effects, sizes):
    """Hold checkpoints fixed and resample matched puzzle differences within each size."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap = np.zeros(BOOTSTRAP_DRAWS)
    for size in np.unique(sizes):
        group = puzzle_effects[sizes == size]
        samples = rng.choice(group, size=(BOOTSTRAP_DRAWS, len(group)), replace=True)
        bootstrap += samples.sum(axis=1) / len(sizes)
    return np.quantile(bootstrap, [0.025, 0.975])


def comparisons(scores, panels):
    rows = []
    for task, pairs in PAIRS.items():
        sizes = np.array([size for _, size in panels[task]])
        for left, right in pairs:
            seeds = EXPLORATORY_SEEDS if "Fresh-1e-6" in (left, right) else SEEDS[task]
            for label, metric in METRICS.items():
                differences = np.array([
                    100 * (scores[task, seed, left][metric] - scores[task, seed, right][metric])
                    for seed in seeds
                ])
                seed_effects = differences.mean(axis=1).tolist()
                mean = statistics.mean(seed_effects)
                radius = T975[len(seeds) - 1] * statistics.stdev(seed_effects) / math.sqrt(len(seeds))
                low, high = puzzle_interval(differences.mean(axis=0), sizes)
                rows.append({
                    "task": task, "left": left, "right": right, "metric": label,
                    "seeds": " ".join(map(str, seeds)), "n": len(seeds), "mean_difference_pp": mean,
                    "seed_t95_low_pp": mean - radius, "seed_t95_high_pp": mean + radius,
                    "conditional_puzzle_boot95_low_pp": low, "conditional_puzzle_boot95_high_pp": high,
                    "label": cohort(left, right), "per_seed_differences_pp": " ".join(map(str, seed_effects)),
                })
    return rows


def build(root):
    outputs, checkpoints, puzzle_ids = {}, {}, {}
    for split in ("test", "validation"):
        index, panels, scores, checkpoints[split] = read_split(root, split)
        puzzle_ids[split] = {task: {puzzle for puzzle, _ in panel} for task, panel in panels.items()}
        outputs[f"{split}-endpoints.csv"] = index
        outputs[f"paired-{split}-comparisons.csv"] = comparisons(scores, panels)
        if split == "validation":
            outputs["validation-curves.csv"] = validation_curves(root, index, panels)
    if checkpoints["test"] != checkpoints["validation"]:
        raise ValueError("Test and validation checkpoint IDs differ")
    for task in ARMS:
        if puzzle_ids["test"][task] & puzzle_ids["validation"][task]:
            raise ValueError(f"{task}: test and validation puzzle IDs overlap")
    for name, rows in outputs.items():
        with (root / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    build(ROOT)
