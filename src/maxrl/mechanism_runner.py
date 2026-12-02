"""Run a list of mechanism-study shards on one Linux GPU machine, then shut it down.

Shards run in the given order. Finished shards are skipped. A failed shard is
retried once; a second failure stops the list. Either way the machine is shut
down at the end (unless ``--no-shutdown``). Every attempt is appended to
``<root>/runner-log.jsonl`` with the shard's hashes, elapsed time, GPU and commit.

Typical use, detached so it survives a dropped SSH connection::

    nohup python -m maxrl.mechanism_runner --root runs/mechanism \\
        --manifest data/manifest.json discovery-old_rate-0 ... > runner.out 2>&1 &
"""

import argparse
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .mechanism import freeze_assignment
from .mechanism_collect import (REPO, collect_shard, is_finished, parse_shard,
                                pinned_manifest_sha256, shard_ids)

SHUTDOWN = ("sudo", "shutdown", "-h", "now")
ATTEMPTS = 2


def git_commit(repo=REPO):
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                           check=True, capture_output=True, text=True).stdout.strip()
    return commit, bool(dirty)


def _log(root, entry):
    path = Path(root) / "runner-log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"utc": datetime.now(timezone.utc).isoformat(), **entry}
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry), flush=True)


def default_loader(device):
    def load():
        import torch
        from .config import load_config
        from .model import checkpoint_id, load_policy

        config = load_config(REPO / "configs/main.json")
        if config.max_new_tokens != 377:
            raise ValueError("configs/main.json no longer uses the 377-token limit")
        model, tokenizer = load_policy(config.model, device=device, dtype="float32",
                                       revision=config.revision)
        gpu = torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None
        return model, tokenizer, checkpoint_id(config.model, config.revision), gpu
    return load


def run(shards, *, root, manifest, loader, collect=collect_shard, commit=None,
        shutdown=SHUTDOWN, expected_manifest_sha256=None, collect_options=None):
    """Return 0 when every shard is finished and 1 when a shard failed twice."""
    for s in shards:
        parse_shard(s)
    if len(set(shards)) != len(shards):
        raise ValueError("a shard is listed twice")
    commit = commit or git_commit()
    freeze_assignment(root, manifest)
    status = 1
    try:
        loaded = None
        for shard in shards:
            if is_finished(root, shard):
                _log(root, {"shard": shard, "event": "skipped_finished"})
                continue
            for attempt in range(1, ATTEMPTS + 1):
                started = time.perf_counter()
                try:
                    if loaded is None:
                        loaded = loader()
                    model, tokenizer, checkpoint, gpu = loaded
                    record = collect(root, shard, model, tokenizer, manifest=manifest,
                                     checkpoint=checkpoint, commit=commit[0], gpu=gpu,
                                     expected_manifest_sha256=expected_manifest_sha256,
                                     **(collect_options or {}))
                    _log(root, {"shard": shard, "event": "finished", "attempt": attempt,
                                "elapsed_seconds": time.perf_counter() - started, "gpu": gpu,
                                "commit": commit[0], "dirty_worktree": commit[1],
                                "sha256": None if record is None else record["sha256"]})
                    break
                except Exception as error:  # noqa: BLE001, a failure is logged and retried once
                    _log(root, {"shard": shard, "event": "failed", "attempt": attempt,
                                "elapsed_seconds": time.perf_counter() - started,
                                "commit": commit[0], "error": repr(error),
                                "traceback": traceback.format_exc()})
            else:
                _log(root, {"shard": shard, "event": "stopped_after_two_failures"})
                return 1
        status = 0
        _log(root, {"event": "list_done", "shards": list(shards)})
        return 0
    finally:
        if shutdown:
            _log(root, {"event": "shutdown", "status": status})
            subprocess.run(list(shutdown), check=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shards", nargs="*", help="shard ids, e.g. discovery-old_rate-0")
    parser.add_argument("--all", action="store_true", help="run all 32 shards")
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-shutdown", action="store_true")
    args = parser.parse_args(argv)
    shards = shard_ids() if args.all else args.shards
    if not shards:
        parser.error("name shards or pass --all")
    commit = git_commit()
    if commit[1]:
        parser.error("the repository has uncommitted changes; run a pushed commit")
    sys.exit(run(shards, root=args.root, manifest=args.manifest, loader=default_loader(args.device),
                 commit=commit, shutdown=None if args.no_shutdown else SHUTDOWN,
                 expected_manifest_sha256=pinned_manifest_sha256()))


if __name__ == "__main__":
    main()
