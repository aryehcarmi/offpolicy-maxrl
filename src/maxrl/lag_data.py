"""Verified Countdown response banks and held-out panels for the lag-window study."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import tempfile

import numpy as np

from .data import Puzzle, digest, load_panel
from .prompts import validate_prompt
from .schema import Response, read_responses, write_responses

SPLIT_SHA = "abdb27fbeeefdae2c9f6cce441811af401e07937f9b6bd4693f8a5cabb556186"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
STUDY = "final-lag-window-v1"
BANK_COUNTS = {"candidates": 8, "old-probes": 16, "current-probes": 16}


def stable_json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def freeze_json(path, value):
    """Create a whole file or verify a byte-identical previous publication."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = stable_json(value)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"conflicting immutable artifact: {path}")
        return path
    # Claim the bytes with a nonempty directory rename. A competing writer
    # cannot replace a published nonempty directory, even on a Volume with
    # no hard-link support. The claim also survives a crash before publication.
    claim = path.with_name("." + path.name + ".frozen")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "claim"
        staged.mkdir()
        (staged / "value").write_bytes(content)
        try:
            staged.rename(claim)
        except OSError:
            if not claim.is_dir():
                raise
        if (claim / "value").read_bytes() != content:
            raise ValueError(f"conflicting immutable artifact: {path}")
        published = Path(tmp) / "value"
        published.write_bytes(content)
        published.replace(path)
    return path


def _verify(path, expected):
    if expected is None or digest(path) != expected:
        raise ValueError(f"source checksum mismatch: {path}")


def select_final_panel(population, poster, excluded):
    if len({p.puzzle_id for p in population}) != len(population):
        raise ValueError("duplicate held-out puzzle")
    quota = Counter(len(p.numbers) for p in poster)
    blocked = set(excluded) | {p.puzzle_id for p in poster}
    unique = sorted((p for p in population if p.puzzle_id not in blocked),
                    key=lambda p: hashlib.sha256(f"{STUDY}|{p.puzzle_id}".encode()).digest())
    chosen = []
    for size, n in sorted(quota.items()):
        group = [p for p in unique if len(p.numbers) == size][:n]
        if len(group) != n:
            raise ValueError(f"insufficient eligible held-out puzzles of size {size}")
        chosen.extend(group)
    return chosen


def freeze_final_panel(split, out, extra_exclusions=()):
    split = Path(split)
    _verify(split, SPLIT_SHA)
    info = json.loads(split.read_bytes())
    entry = info["panels"]["test_population"]
    source = split.parent / entry["file"]
    _verify(source, entry["sha256"])
    population = [Puzzle(**json.loads(line)) for line in source.read_text().splitlines()]
    if len(population) != entry["count"]:
        raise ValueError("incomplete test population")
    poster = load_panel(split, "test")
    excluded = set()
    sources = {}
    for name in ("test", "validation", "discovery", "confirmation"):
        rows = load_panel(split, name)
        sources[name] = {"sha256": info["panels"][name]["sha256"], "count": len(rows)}
        excluded.update(p.puzzle_id for p in rows)
    for path in map(Path, extra_exclusions):
        if path.name in sources:
            raise ValueError("duplicate exclusion source name")
        ids = [json.loads(line)["puzzle_id"] for line in path.read_text().splitlines()]
        sources[path.name] = {"sha256": digest(path), "count": len(ids)}
        excluded.update(ids)
    chosen = select_final_panel(population, poster, excluded)
    rows = [asdict(p) for p in chosen]
    return freeze_json(out, {"version": 1, "study": STUDY, "split_sha256": SPLIT_SHA,
                             "population_sha256": entry["sha256"], "exclusions": sources,
                             "excluded_in_population": sum(p.puzzle_id in excluded for p in population),
                             "rows_sha256": hashlib.sha256(stable_json(rows)).hexdigest(), "puzzles": rows})


def read_final_panel(path):
    data = json.loads(Path(path).read_bytes())
    rows = data["puzzles"]
    if (data["study"] != STUDY or data["version"] != 1 or data["split_sha256"] != SPLIT_SHA
            or hashlib.sha256(stable_json(rows)).hexdigest() != data["rows_sha256"]):
        raise ValueError("incorrect final test manifest")
    puzzles = [Puzzle(**row) for row in rows]
    if len({p.puzzle_id for p in puzzles}) != 256 or Counter(len(p.numbers) for p in puzzles) != {3:114, 4:142}:
        raise ValueError("incorrect final test panel or strata")
    return puzzles


def stream_key(role, seed, step, puzzle_id, arm=None):
    from .rollout import stream_seed
    roles = {*BANK_COUNTS, "shuffles", "validation", "test"}
    if role not in roles or (role == "current-probes") != (arm is not None):
        raise ValueError("arm identity is required only for current-probe streams")
    return stream_seed(seed, STUDY, role, step, puzzle_id, arm)


def prompt_schedule(train, seed, first, last):
    """Reproduce maxrl.train's draw without replacement at each global update."""
    from .rollout import stream_seed
    if not 1 <= first <= last:
        raise ValueError("invalid global step interval")
    rng = np.random.default_rng(stream_seed(seed, "training-prompt-order"))
    for step in range(1, last + 1):
        indices = rng.choice(len(train), 32, replace=False)
        if step >= first:
            yield step, [train[i] for i in indices]


def sample_groups(model, tokenizer, puzzles, *, role, seed, step, checkpoint_id, arm=None, microbatch=8):
    from .rollout import sample_puzzle
    pool = f"{STUDY}/{seed}/{role}/{arm or 'shared'}/{step}"
    return [sample_puzzle(model, tokenizer, puzzle, BANK_COUNTS[role], checkpoint_id=checkpoint_id,
                          seed=stream_key(role, seed, step, puzzle.puzzle_id, arm), pool=pool,
                          microbatch=microbatch, max_new_tokens=377) for puzzle in puzzles]


def bank_path(root, role, seed, step, arm=None):
    if role not in BANK_COUNTS or (role == "current-probes") != bool(arm):
        raise ValueError("invalid bank role or arm")
    if arm is not None and (Path(arm).name != arm or arm in (".", "..")):
        raise ValueError("invalid arm name")
    return Path(root) / str(seed) / role / (arm or "") / f"step-{step:06d}"


def _validate_groups(groups: list[list[Response]], role, checkpoint_id, puzzle_ids):
    puzzle_ids = list(puzzle_ids)
    if len(puzzle_ids) != 32 or len(set(puzzle_ids)) != 32 or len(groups) != 32:
        raise ValueError("expected exactly 32 distinct puzzle groups per batch")
    sample_ids = set()
    pools = set()
    for group, puzzle_id in zip(groups, puzzle_ids, strict=True):
        if len(group) != BANK_COUNTS[role]:
            raise ValueError(f"incorrect sample count for {puzzle_id}")
        for row in group:
            if (row.puzzle_id != puzzle_id or row.prompt_ids != group[0].prompt_ids
                    or row.checkpoint_id != checkpoint_id or row.sample_id in sample_ids):
                raise ValueError("incorrect prompt order, tokens, checkpoint, or repeated draw")
            sample_ids.add(row.sample_id)
            pools.add(row.pool)
    if len(pools) != 1:
        raise ValueError("mixed sampling pools within bank")
    return pools.pop()


def _groups_from_rows(rows):
    return [list(group) for _, group in itertools.groupby(rows, key=lambda row: row.puzzle_id)]


def load_bank(root, role, seed, global_step, checkpoint_id, puzzle_ids, *, arm=None):
    path = bank_path(root, role, seed, global_step, arm)
    info = json.loads((path / "bank.json").read_bytes())
    expected = (STUDY, 1, role, seed, global_step, checkpoint_id, arm, list(puzzle_ids))
    found = tuple(info[k] for k in ("study", "version", "role", "seed", "global_step", "checkpoint_id",
                                    "arm", "puzzle_ids"))
    if found != expected:
        raise ValueError(f"bank provenance mismatch: {path}")
    _verify(path / "rows.jsonl", info["rows_sha256"])
    groups = _groups_from_rows(read_responses(path / "rows.jsonl"))
    if _validate_groups(groups, role, checkpoint_id, expected[-1]) != info["pool"]:
        raise ValueError("bank pool does not match metadata")
    return groups


def store_bank(root, role, seed, step, checkpoint_id, groups, *, origin, arm=None):
    path = bank_path(root, role, seed, step, arm)
    if not groups or any(not group for group in groups):
        raise ValueError("empty response groups")
    ids = [group[0].puzzle_id for group in groups]
    pool = _validate_groups(groups, role, checkpoint_id, ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "bank"
        staged.mkdir()
        write_responses(staged / "rows.jsonl", itertools.chain.from_iterable(groups), exclusive_writer=True)
        info = {"study": STUDY, "version": 1, "role": role, "origin": origin, "arm": arm,
                "seed": seed, "global_step": step, "pool": pool, "checkpoint_id": checkpoint_id,
                "puzzle_ids": ids, "rows_sha256": digest(staged / "rows.jsonl")}
        (staged / "bank.json").write_bytes(stable_json(info))
        try:
            staged.rename(path)
        except OSError:
            if not path.is_dir() or (path / "bank.json").read_bytes() != stable_json(info):
                raise
            load_bank(root, role, seed, step, checkpoint_id, ids, arm=arm)
    return path


def verified_source(run, checkpoint, split):
    run, checkpoint, split = map(Path, (run, checkpoint, split))
    attempt = json.loads((run.parent / "attempt.json").read_bytes())
    hashes = attempt["sha256"]
    _verify(run / "run.json", hashes.get("output/run.json"))
    _verify(split, SPLIT_SHA)
    info = json.loads((run / "run.json").read_bytes())
    validate_prompt(info["prompt"])
    config = info["config"]
    expected = {"method": "count", "lr": 1e-6, "refresh_every": 64, "updates": 128,
                "model": "Qwen/Qwen3-0.6B", "revision": MODEL_REVISION, "max_new_tokens": 377,
                "prompts_per_step": 32, "responses_per_prompt": 8}
    if (any(config[k] != v for k, v in expected.items()) or config["seed"] not in range(101, 106)
            or info["manifest_sha256"] != SPLIT_SHA or info["runtime"]["dtype"] != "float32"
            or attempt["status"] != "completed"):
        raise ValueError("unexpected historical Count trajectory")
    prefix = "output/checkpoints/step-000064/"
    paths = {k[len(prefix):]: v for k, v in hashes.items() if k.startswith(prefix)}
    if not any(k.endswith((".safetensors", ".bin")) for k in paths) or "maxrl_checkpoint.json" not in paths:
        raise ValueError("missing archived Count-64 weight digests")
    for filename, sha in paths.items():
        _verify(checkpoint / filename, sha)
    actual_files = {p.relative_to(checkpoint).as_posix() for p in checkpoint.rglob("*") if p.is_file()}
    if actual_files != set(paths):
        raise ValueError("unverified files in historical checkpoint")
    identity = f"{info['run_id']}/step-000064"
    marker = json.loads((checkpoint / "maxrl_checkpoint.json").read_bytes())
    validate_prompt(marker["prompt"])
    if identity != marker["checkpoint_id"]:
        raise ValueError("wrong Count-64 checkpoint")
    return info, hashes, identity


def _check_archived_tokens(tokenizer, eos_ids, groups, puzzles, seed, step, pool):
    from .prompts import prompt_ids
    from .rollout import stream_seed
    from .verifier import verify
    base = stream_seed(seed, "training-rollout", step - 1)
    for group, puzzle in zip(groups, puzzles, strict=True):
        prefix = prompt_ids(tokenizer, puzzle)
        draw_seed = stream_seed(base, puzzle.puzzle_id)
        texts = tokenizer.batch_decode([row.response_ids[:sum(row.response_mask)] for row in group],
                                      skip_special_tokens=True)
        for i, (row, text) in enumerate(zip(group, texts, strict=True)):
            length = sum(row.response_mask)
            ids = row.response_ids[:length]
            ends = [int(token in eos_ids) for token in ids]
            if (row.prompt_ids != prefix or row.sample_id != f"{pool}/{puzzle.puzzle_id}/{draw_seed}/{i}"
                    or length > 377 or ends != row.eos_mask[:length] or (not ends[-1] and length != 377)
                    or row.reward != int(verify(text, puzzle.numbers, puzzle.target))):
                raise ValueError(f"record conflicts with original prompt, sampling or verifier: {row.sample_id}")


def prepare_banks(command, run, checkpoint, split, root, start, end, device, *, on_step=None,
                  regenerate_missing=False):
    from .config import Runtime
    from .evaluate import generate_groups
    from .model import load_policy
    from .rollout import stream_seed
    if not 65 <= start <= end <= 128:
        raise ValueError("bank preparation is restricted to global steps 65 through 128")
    run = Path(run)
    info, hashes, identity = verified_source(run, checkpoint, split)
    seed = info["config"]["seed"]
    runtime = Runtime(**{**info["runtime"], "device": device})
    train = load_panel(split, "train")
    model = tokenizer = None
    if command == "recover":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        generation = json.loads((Path(checkpoint) / "generation_config.json").read_bytes())
        eos = generation.get("eos_token_id", tokenizer.eos_token_id)
        eos_ids = {eos} if isinstance(eos, int) else set(eos)
    role = "old-probes" if command == "old-probes" else "candidates"
    for step, puzzles in prompt_schedule(train, seed, start, end):
        dest = bank_path(root, role, seed, step)
        ids = [p.puzzle_id for p in puzzles]
        if dest.exists():
            load_bank(root, role, seed, step, identity, ids)
            if on_step is not None:
                on_step(step)
            print(f"verified {dest}", flush=True)
            continue
        name = f"responses/train-{step:06d}.jsonl"
        source = run / name
        pool = f"{info['run_id']}/train/{step}"
        if role == "candidates" and source.is_file():
            sha = hashes.get("output/" + name)
            _verify(source, sha)
            groups = _groups_from_rows(read_responses(source))
            if _validate_groups(groups, role, identity, ids) != pool:
                raise ValueError(f"archived candidate pool mismatch: {source}")
            _check_archived_tokens(tokenizer, eos_ids, groups, puzzles, seed, step, pool)
            origin = {"kind": "archived", "sha256": sha}
        else:
            if role == "candidates" and not regenerate_missing:
                raise FileNotFoundError(f"{source}: restore archived shard or explicitly regenerate a lost block")
            if model is None:
                model, tokenizer = load_policy(checkpoint, device=device, dtype=runtime.dtype)
            if role == "candidates":
                groups = generate_groups(model, tokenizer, puzzles, 8, identity=identity, pool=pool,
                                         seed=stream_seed(seed, "training-rollout", step - 1),
                                         runtime=runtime, token_cap=377)
                origin = {"kind": "regenerated", "run_sha256": hashes["output/run.json"]}
            else:
                groups = sample_groups(model, tokenizer, puzzles, role=role, seed=seed, step=step,
                                       checkpoint_id=identity, microbatch=runtime.generation_batch)
                origin = {"kind": "independent-old-probes", "run_sha256": hashes["output/run.json"]}
        _validate_groups(groups, role, identity, ids)
        store_bank(root, role, seed, step, identity, groups, origin=origin)
        if on_step is not None:
            on_step(step)
        print(f"published {dest}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    final = sub.add_parser("freeze-final")
    final.add_argument("--split", type=Path, required=True)
    final.add_argument("--exclude", type=Path, action="append", default=[])
    final.add_argument("--out", type=Path, required=True)
    for command in ("recover", "old-probes"):
        job = sub.add_parser(command)
        for name in ("run", "checkpoint", "split", "root"):
            job.add_argument("--" + name, required=True, type=Path)
        job.add_argument("--start", required=True, type=int)
        job.add_argument("--end", required=True, type=int)
        job.add_argument("--device", default="cuda")
        if command == "recover":
            job.add_argument("--regenerate-missing", action="store_true",
                             help="regenerate only after confirming the archived shard is unavailable")
    args = p.parse_args()
    if args.command == "freeze-final":
        print(freeze_final_panel(args.split, args.out, args.exclude))
    else:
        prepare_banks(**vars(args))


if __name__ == "__main__":
    main()
