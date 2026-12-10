"""Verify the complete B104 response bank, then append only verified missing exports."""
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BANK_CODE = HERE.parent / "banks"
ROOT = HERE.parents[1]
ARTIFACTS = ROOT.parents[1]
PROJECT = ARTIFACTS.parent
EXT = ROOT / "extension/extension-b104-shard0-a2"
PREFIX = Path("banks/B/104")
PRIVATE = "dec10-b104-private-recovery-v1"
TARGET = "dec10-overnight-exploratory-v1"
SLOT = "2-countdown-104-B-sampler96-0-generate-s0"
MISSING = tuple(range(100, 105))
sys.path.insert(0, str(BANK_CODE))


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()


def step_files(step):
    return [PREFIX / "candidates" / f"step-{step:06d}" / name
            for name in ("bank.json", "rows.jsonl")]


def verify_local():
    import generate as bank

    args = SimpleNamespace(seed=104, source_root=PROJECT/"offpolicy-maxrl",
                           input_root=ROOT/"inputs", output_root=EXT)
    source = read(bank.METADATA)["104"]
    directory = EXT / PREFIX
    five = read(EXT / "five-batches.json")
    config = read(EXT / "manifest.json")
    if (five["cohort"], five["seed"], five["parent_id"], five["responses"]) != (
            config["cohort"], 104, source["parent_id"], 1280):
        raise ValueError("Five-batch receipt identity mismatch")
    batch_root = EXT / "banks/B"
    steps = [bank.check_bank(batch_root, 104, step, source["parent_id"], puzzles, bank.origin(source))
             for step, puzzles in bank.checked_steps(args, source, range(97, 105))]
    if five["steps"] != steps[3:]:
        raise ValueError("Five recovered batch hashes disagree with worker")
    for original in steps[:3]:
        if original["rows_sha256"] != config["original_rows_sha256"][str(original["global_step"])]:
            raise ValueError("Original partial shard changed")
    shard = dict(cohort=bank.LABEL, seed=104, candidate_set="B", shard=0,
                 parent_id=source["parent_id"], steps=steps, generated_responses=2048)
    bank.freeze_json(directory / "shard-0.json", shard)
    result = bank.verify(args)
    if len(result["steps"]) != 32 or result["responses"] != 8192:
        raise ValueError("Verification incomplete")


def immutable(path, data):
    from collect import write_once

    write_once(path, data)


def mirror(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha(source.read_bytes()) != sha(target.read_bytes()):
            raise ValueError(f"Existing assembly conflicts: {target.name}")
        return
    try:
        os.link(source, target)
    except OSError:
        immutable(target, source.read_bytes())


def publish():
    import modal

    if (os.environ.get("MODAL_PROFILE") != "profile-secondary" or
            modal.Workspace.from_context().hydrate().name != "aryehcarmi"):
        raise ValueError("Wrong recovery workspace")
    private = modal.Volume.from_name(PRIVATE, environment_name="main")
    target = modal.Volume.from_name(TARGET, environment_name="main")
    handle = read(EXT / "handle.json")["handle"]
    call = modal.FunctionCall.from_id(handle)
    result = call.get(timeout=4950)
    immutable(EXT / "provider-result.json", encoded(result))
    receipt = b"".join(private.read_file("receipt.json"))
    worker = json.loads(receipt)
    if worker != result or result.get("handle") != handle:
        raise ValueError("Worker/provider receipt mismatch")
    immutable(EXT / "worker-receipt.json", receipt)
    immutable(EXT / "worker.log", b"".join(private.read_file("worker.log")))
    if result.get("status") != "complete":
        journal(result, complete=False)
        raise RuntimeError("Five-batch recovery failed; receipt and log retained")
    immutable(EXT / "five-batches.json", b"".join(private.read_file("five-batches.json")))
    new_paths = [p for step in MISSING for p in step_files(step)]
    for p in new_paths:
        immutable(EXT / p, b"".join(private.read_file(p.as_posix())))
    previous = [p for step in range(97, 129) if step not in MISSING for p in step_files(step)]
    previous.extend(PREFIX / f"shard-{i}.json" for i in (1, 2, 3))
    for p in previous:
        mirror(ROOT / p, EXT / p)
    release = Path((ARTIFACTS / "controller/release.path").read_text().strip())
    subprocess.run([str(PROJECT / "offpolicy-maxrl/.venv/bin/python"), str(HERE/"finalize.py"),
                    "--verify-local"], check=True,
                   env={**os.environ, "PYTHONDONTWRITEBYTECODE":"1", "PYTHONPATH":str(release/"src")})
    new_paths.append(PREFIX / "shard-0.json")
    remote = {r.path.lstrip("/") for r in target.listdir(PREFIX.as_posix(), recursive=True)}

    def compare(rel):
        if sha(b"".join(target.read_file(rel.as_posix()))) != sha((EXT / rel).read_bytes()):
            raise ValueError(f"Shared bytes conflict for {rel}")

    def append_paths(paths):
        existing = [p for p in paths if p.as_posix() in remote]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(compare, existing))
        absent = [p for p in paths if p.as_posix() not in remote]
        if absent:
            with target.batch_upload(force=False) as batch:
                for p in absent:
                    batch.put_file(EXT / p, p.as_posix())
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(compare, absent))

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(compare, previous))
    append_paths(new_paths)
    ready = PREFIX / "ready.json"
    append_paths([ready])
    for rel in [*new_paths, ready]:
        mirror(EXT/rel, ROOT/rel)

    published = sha((EXT / ready).read_bytes())
    # Use the recorded fruit of the one attempt as a stable timestamp on recovery restart.
    finished = dt.datetime.fromtimestamp(result["finished_unix"], dt.timezone.utc).isoformat()
    record = dict(verified=True, seed=104, candidate_set="B", responses=8192,
                  downloaded_steps=32, completed_shards=4, generated_this_attempt=1280,
                  receipt_sha256=published, ready_before_0330=False, last_shard_finished=finished,
                  workspace="aryehcarmi", volume=TARGET, key=ready.as_posix(),
                  recovery=read(EXT/"manifest.json")["cohort"], handle=handle)
    immutable(EXT / "verified.json", encoded(record))
    # Original 03:30 collection snapshot is archived byte-for-byte in this extension.
    from collect import write_once
    import operations
    with operations.guard():
        operations.atomic(ROOT/PREFIX/"collection.json", record)
    journal(result, complete=True, verified_sha256=published)
    print(json.dumps(record, sort_keys=True), flush=True)


def journal(result, complete, verified_sha256=None):
    import operations

    reservation = read(EXT / "reservation.json")
    original = read(ROOT / "attempts" / (SLOT + "-a1.json"))
    ident = SLOT + "-a2"
    record = {**result, "id":ident, "extension":"extension-b104-shard0-a2",
              "result":{"generated_responses":result.get("generated_responses", 0),
                        "recovered_steps":list(MISSING) if complete else [],
                        "ready_sha256":verified_sha256}}
    start = dt.datetime.fromisoformat(reservation["recorded_at"]).timestamp()
    amount = min(reservation["reserved_usd"], (result["gpu_seconds"] + 85) * operations.RESERVE_RATE / 3600)
    row = dict(attempt=2, slot=SLOT, handle=result["handle"], workspace="aryehcarmi",
               submitted=start, finished=result["finished_unix"], state="complete" if complete else "failed",
               record=record, reserved_usd=reservation["reserved_usd"], estimated_usd=amount,
               request={**original["request"], "id":ident, "step":"100-104", "seconds":4500,
                        "extension":"post-cutoff recovery", "recovery_of":original["request"]["id"]})
    with operations.guard():
        immutable(ROOT/"attempts"/(ident+".json"), encoded(row))
    print(json.dumps(dict(handle=result["handle"], gpu_seconds=result["gpu_seconds"],
                          estimated_usd=amount), sort_keys=True), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify-local"]:
        verify_local()
    elif sys.argv[1:] == ["--publish"]:
        sys.path.insert(0, str(HERE.parent))
        publish()
    else:
        raise SystemExit("Use --publish (Modal interpreter) or --verify-local (release interpreter).")
