"""Generate or verify shards of the exploratory short-lag Countdown response bank."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from maxrl.data import digest, load_panel
from maxrl.lag_data import bank_path, freeze_json, load_bank, prompt_schedule, store_bank
from maxrl.lag_engine import RunManifest
from maxrl.lag_runtime import Worker, check_hashes, read
from maxrl.model import checkpoint_id

LABEL = "added Dec 10, exploratory"
METADATA = Path(__file__).with_name("source-fingerprints.json")


def find_input(rel, native, overlay):
    path = overlay / rel
    return path if path.exists() else native / rel


def origin(source):
    return dict(kind="regenerated-refresh-once", cohort=LABEL, candidate_set="B",
                r1_manifest_sha256=source["r1_manifest_sha256"],
                parent_weights_sha256=source["parent_hashes"]["model.safetensors"])


def shard_steps(shard):
    if shard not in range(4):
        raise ValueError("A four-way bank shard must be numbered 0 through 3")
    return range(97 + 8 * shard, 105 + 8 * shard)


def row_ids(puzzles):
    return [puzzle.puzzle_id for puzzle in puzzles]


def checked_steps(args, source, steps):
    manifest_rel = Path(source["r1_manifest"]["inputs"]["split_manifest"]).relative_to("/countdown")
    split = find_input(manifest_rel, args.source_root, args.input_root)
    if digest(split) != source["split_hash"]:
        raise ValueError("Countdown training split differs from frozen source")
    train = load_panel(split, "train")
    for step, puzzles in prompt_schedule(train, args.seed, min(steps), max(steps)):
        ids = row_ids(puzzles)
        encoded = json.dumps(ids, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != source["prompt_hashes"][str(step)]:
            raise ValueError(f"Prompt order differs from archived R1 step {step}")
        yield step, puzzles


def check_bank(root, seed, step, parent, puzzles, provenance):
    ids = row_ids(puzzles)
    groups = load_bank(root, "candidates", seed, step, parent, ids)
    path = bank_path(root, "candidates", seed, step)
    info = read(path / "bank.json")
    pool = f"lag-window-v1/countdown/{seed}/refresh-once/{step}/Refresh-once/{parent}"
    if info["pool"] != pool or info["origin"] != provenance or len(groups) != 32:
        raise ValueError(f"Wrong short-lag bank provenance for seed {seed}, step {step}")
    return dict(global_step=step, rows_sha256=info["rows_sha256"],
                bank_sha256=digest(path / "bank.json"), responses=sum(map(len, groups)),
                tokens=sum(sum(row.response_mask) for group in groups for row in group))


def generate(args):
    source = read(METADATA)[str(args.seed)]
    manifest = RunManifest(**source["r1_manifest"])
    model_rel = Path(manifest.inputs["parent"]).relative_to("/countdown")
    checkpoint = find_input(model_rel, args.source_root, args.input_root)
    check_hashes(checkpoint, source["parent_hashes"])
    parent = checkpoint_id(checkpoint)
    if parent != source["parent_id"]:
        raise ValueError("Wrong update-96 fork checkpoint")
    root = args.output_root / "banks/B"
    receipt = root / str(args.seed) / f"shard-{args.shard}.json"
    steps = shard_steps(args.shard)
    worker = Worker(manifest, receipt.parent, "cuda", None)
    expected = origin(source)
    rows = []
    model = tok = None
    generated = 0
    started = time.monotonic()
    for step, puzzles in checked_steps(args, source, steps):
        path = bank_path(root, "candidates", args.seed, step)
        if not path.is_dir():
            if model is None:
                model, tok = worker.model_at(checkpoint)
                model.requires_grad_(False)
            groups = worker.group(model, tok, puzzles, 8, parent, "refresh-once", step)
            store_bank(root, "candidates", args.seed, step, parent, groups, origin=expected)
            generated += 256
        rows.append(check_bank(root, args.seed, step, parent, puzzles, expected))
        print(f"bank B seed {args.seed}, global step {step} verified", flush=True)
    record = dict(cohort=LABEL, seed=args.seed, candidate_set="B", shard=args.shard,
                  parent_id=parent, steps=rows, generated_responses=len(rows) * 256)
    freeze_json(receipt, record)
    print(json.dumps(dict(completed_shard=args.shard, seed=args.seed, generated_this_attempt=generated,
                          elapsed_seconds=round(time.monotonic() - started, 2))), flush=True)
    return record


def verify(args):
    """Require all four disjoint receipts and recheck the content of all 32 stored batches."""
    source = read(METADATA)[str(args.seed)]
    root = args.output_root / "banks/B"
    seed_dir = root / str(args.seed)
    records = []
    for shard in range(4):
        rec = read(seed_dir / f"shard-{shard}.json")
        if (rec["cohort"], rec["seed"], rec["shard"], rec["parent_id"],
                [row["global_step"] for row in rec["steps"]]) != (
                    LABEL, args.seed, shard, source["parent_id"], list(shard_steps(shard))):
            raise ValueError("Wrong shard receipt")
        records.extend(rec["steps"])
    checked = [check_bank(root, args.seed, step, source["parent_id"], puzzles, origin(source))
               for step, puzzles in checked_steps(args, source, range(97, 129))]
    if checked != records or sum(r["responses"] for r in checked) != 8192:
        raise ValueError("Short-lag bank and shard receipts disagree")
    ready = dict(cohort=LABEL, seed=args.seed, candidate_set="B", parent_id=source["parent_id"],
                 global_steps=[97, 128], responses=8192, steps=checked)
    freeze_json(seed_dir / "ready.json", ready)
    return ready


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True, choices=range(101, 106))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shard", type=int, choices=range(4))
    mode.add_argument("--verify", action="store_true")
    p.add_argument("--source-root", type=Path, default=Path("/countdown"))
    p.add_argument("--input-root", type=Path, default=Path("/overnight/inputs"))
    p.add_argument("--output-root", type=Path, default=Path("/overnight"))
    args = p.parse_args()
    verify(args) if args.verify else generate(args)
