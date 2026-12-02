"""Collect and score mechanism-study response shards from the untrained Qwen.

One shard is one panel, one pool and eight consecutive panel puzzles. Shards are
published as a whole directory by one rename, so a shard's files exist only when
complete, and an existing shard is never overwritten.
"""

import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from .data import digest, load_panel
from .mechanism import (MAX_NEW_TOKENS, PANEL_SIZE, PANELS, POOLS, PUZZLES_PER_SHARD,
                        SAMPLE_SEED, SAMPLING_MICROBATCH)

REPO = Path(__file__).resolve().parents[2]
CHUNKS = PANEL_SIZE // PUZZLES_PER_SHARD


def pinned_manifest_sha256():
    """MANIFEST_SHA256 as pinned in scripts/modal_countdown.py."""
    spec = importlib.util.spec_from_file_location("_modal_countdown",
                                                  REPO / "scripts/modal_countdown.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MANIFEST_SHA256


def shard_ids():
    return [f"{panel}-{pool}-{chunk}" for panel in PANELS for pool in POOLS
            for chunk in range(CHUNKS)]


def parse_shard(shard_id):
    # Pool names contain underscores, never hyphens, so this split is unique.
    parts = shard_id.split("-")
    if len(parts) != 3:
        raise ValueError(f"unknown shard {shard_id}")
    panel, pool, chunk = parts
    if panel not in PANELS or pool not in POOLS or not chunk.isdigit() or int(chunk) >= CHUNKS:
        raise ValueError(f"unknown shard {shard_id}")
    return panel, pool, int(chunk)


def shard_dir(root, shard_id):
    return Path(root) / "shards" / shard_id


def is_finished(root, shard_id):
    return (shard_dir(root, shard_id) / "shard.json").is_file()


def pool_id(checkpoint, panel, pool):
    return f"{checkpoint}/mechanism/{panel}/{pool}"


def puzzle_seed(panel, pool, puzzle_id):
    from .rollout import stream_seed
    return stream_seed(SAMPLE_SEED, "mechanism", panel, pool, puzzle_id)


def collect_shard(root, shard_id, model, tokenizer, *, manifest, checkpoint, commit, gpu,
                  expected_manifest_sha256=None, draws=None, microbatch=SAMPLING_MICROBATCH,
                  max_new_tokens=MAX_NEW_TOKENS):
    """Sample and score one shard. Return its record, or None if it already exists.

    ``draws``, ``microbatch`` and ``max_new_tokens`` are overridable only for tests.
    """
    from .diagnostics import score_rows, staged_directory
    from .prompts import prompt_metadata
    from .rollout import sample_puzzle
    from .schema import write_responses

    if is_finished(root, shard_id):
        return None
    panel, pool, chunk = parse_shard(shard_id)
    manifest = Path(manifest)
    manifest_sha = digest(manifest)
    if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
        raise ValueError(f"manifest digest {manifest_sha} differs from the pinned split")
    draws = POOLS[pool] if draws is None else draws
    puzzles = load_panel(manifest, panel)[chunk * PUZZLES_PER_SHARD:(chunk + 1) * PUZZLES_PER_SHARD]
    if len(puzzles) != PUZZLES_PER_SHARD:
        raise ValueError(f"{panel} does not have {PUZZLES_PER_SHARD} puzzles for chunk {chunk}")
    started = time.perf_counter()
    seeds = {p.puzzle_id: puzzle_seed(panel, pool, p.puzzle_id) for p in puzzles}
    pid = pool_id(checkpoint, panel, pool)
    with staged_directory(shard_dir(root, shard_id)) as dest:
        rows = []
        for puzzle in puzzles:
            rows += sample_puzzle(model, tokenizer, puzzle, draws, checkpoint_id=checkpoint,
                                  pool=pid, seed=seeds[puzzle.puzzle_id], microbatch=microbatch,
                                  max_new_tokens=max_new_tokens)
        sampled = time.perf_counter()
        write_responses(dest / "responses.jsonl", rows)
        scores, log_weights = score_rows(model, rows)
        shape = (len(puzzles), draws)
        np.savez(dest / "scores.npz", scores=scores.reshape(*shape, -1),
                 log_weights=log_weights.reshape(shape),
                 rewards=np.array([r.reward for r in rows], dtype=np.uint8).reshape(shape))
        finished = time.perf_counter()
        record = {
            "version": 1, "shard": shard_id, "panel": panel, "pool": pool, "chunk": chunk,
            "draws_per_puzzle": draws, "puzzle_ids": [p.puzzle_id for p in puzzles],
            "puzzles": [{"puzzle_id": p.puzzle_id, "numbers": p.numbers, "target": p.target}
                        for p in puzzles],
            "seeds": seeds, "sample_seed": SAMPLE_SEED, "pool_id": pid,
            "checkpoint_id": checkpoint, "prompt": prompt_metadata(),
            "manifest_sha256": manifest_sha, "commit": commit, "gpu": gpu,
            "generation_microbatch": microbatch, "max_new_tokens": max_new_tokens,
            "dtype": getattr(model, "_maxrl_dtype", "float32"),
            "elapsed_seconds": {"sampling": sampled - started, "scoring": finished - sampled,
                                "total": finished - started},
            "successes": int(sum(r.reward for r in rows)),
            "generated_tokens": int(sum(sum(r.response_mask) for r in rows)),
            "max_abs_rescored_log_weight": float(np.abs(log_weights).max()),
            "sha256": {name: digest(dest / name) for name in ("responses.jsonl", "scores.npz")},
        }
        (dest / "shard.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record
