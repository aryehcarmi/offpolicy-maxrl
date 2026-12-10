"""Pull terminal receipts/results, index remote weights, and snapshot tagged Modal charges."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "collected"
VOLUME = "dec10-overnight-exploratory-v1"
PROFILE = {"acarmi": "acarmi", "aryehcarmi": "profile-secondary"}
LABEL = "added Dec 10, exploratory"
NOW = lambda: datetime.now(timezone.utc)
ACTIVE = {"reserved", "submitted", "submission_uncertain"}


def store_bytes(dest, chunks, expected_sha256=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    hashed = hashlib.sha256()
    with NamedTemporaryFile("wb", dir=dest.parent, prefix=".pull-", delete=False) as f:
        temp = Path(f.name)
        try:
            for part in chunks:
                hashed.update(part)
                f.write(part)
            f.flush()
            f.close()
            if expected_sha256 is not None and hashed.hexdigest() != expected_sha256:
                raise ValueError(f"Restored batch SHA-256 mismatch: {dest.name}")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    return hashed.hexdigest()


def save(dest, value):
    store_bytes(dest, [(json.dumps(value, allow_nan=False, sort_keys=True, indent=2, default=str) + "\n").encode()])


def read(path):
    return json.loads(path.read_bytes())


def receipt_paths(entry, base):
    rel = PurePosixPath(entry.path.lstrip("/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Unexpected volume listing")
    if not rel.is_relative_to(base):
        rel = base / rel
    return rel


def restored_draws(ident, attempt, receipt):
    """Resolve verified live-restored entries to the original attempt's regular files."""
    req = attempt["request"]
    binding = re.fullmatch(r"5-countdown-(10[1-5])-control-(C|Fresh)-frozen-0-fresh-panel-a2", ident)
    source = ident[:-1] + "1"
    if (not binding or req.get("id") != ident or req.get("retry_of") != source
            or req.get("seed") != int(binding[1]) or req.get("rule") != binding[2]
            or req.get("action") != "fresh-panel" or req.get("candidate_set") != "control"
            or receipt.get("id") != ident or receipt.get("source") != source
            or not attempt.get("handle") or receipt.get("handle") != attempt["handle"]
            or receipt.get("checkpoint_id") != req["checkpoint_id"]
            or receipt.get("panel_sha256") != "1a6848f1d7e5f86bba8714e03de3cadcc67f55a6e1366642be8474caadc51722"):
        raise ValueError("Live batch receipt does not match the confirmation slot")
    hashes = receipt["hashes"]
    names = {f"{i:06}.jsonl" for i in range(0,256,8)}
    if (not isinstance(hashes, dict) or not hashes.keys() <= names
            or receipt.get("restored_puzzles") != 8 * len(hashes)
            or not all(isinstance(v, str) and re.fullmatch(r"[a-f0-9]{64}", v) for v in hashes.values())):
        raise ValueError("Invalid live batch inventory")
    draws = PurePosixPath("sealed/test-draws")
    return {PurePosixPath("runs")/ident/draws/name: (PurePosixPath("runs")/source/draws/name, sha)
            for name, sha in hashes.items()}


def already_collected(directory, ident, attempt):
    index = directory / "indices" / (ident + ".json")
    if not index.is_file():
        return False
    saved = read(index)
    if not saved.get("finalized"):
        return False
    audit = directory / "runs" / ident / "live-restored-batches.json"
    if audit.is_file():
        indexed = {e["path"]: e["sha256"] for e in saved["collected"]}
        restored = restored_draws(ident, attempt, read(audit))
        return all(indexed.get(str(rel)) == sha and (directory / rel).is_file() and not (directory / rel).is_symlink()
                   for rel, (_, sha) in restored.items())
    return True


def collect_job(volume, account, ident, attempt, entries):
    from modal.exception import ResourceExhaustedError
    directory = LOCAL / account
    index = directory / "indices" / (ident + ".json")
    if already_collected(directory, ident, attempt):
        return
    # A killed function may have no remote output. Keep the observed API outcome.
    save(directory / "attempts" / (ident + ".json"), attempt)
    files = {}
    remote_weights = []
    for rel, size in entries:
        if "checkpoint" in rel.parts or rel.suffix in (".bin", ".safetensors"):
            remote_weights.append({"path": str(rel), "size_bytes":size})
        elif rel.suffix in (".json", ".jsonl", ".log", ".csv", ".txt"):
            files[rel] = (rel, size, None)
    def get(item):
        rel, (source, size, expected_sha256) = item
        dest = directory / rel
        for backoff in (0, 4, 12, 32):
            if backoff:
                time.sleep(backoff)
            try:
                hashed = store_bytes(dest, volume.read_file(str(source)), expected_sha256)
                break
            except ResourceExhaustedError:
                if backoff == 32:
                    raise
        actual_size = dest.stat().st_size
        if size is not None and actual_size != size:
            raise OSError(f"Size changed during collection: {rel}")
        return {"path":str(rel), "size_bytes":actual_size, "sha256":hashed}
    pulled = []
    audit = PurePosixPath("runs") / ident / "live-restored-batches.json"
    if audit in files:
        pulled.append(get((audit, files.pop(audit))))
        for rel, (source, sha) in restored_draws(ident, attempt, read(directory / audit)).items():
            # Listings can omit symlinks or give only the length of their text target.
            files[rel] = (source, None, sha)
    with ThreadPoolExecutor(max_workers=8) as workers:
        pulled.extend(workers.map(get, files.items()))
    record = attempt.get("record", {})
    status = attempt["state"]
    remote_receipt = directory / "receipts" / ident / "worker.json"
    final = remote_receipt.exists() and bool(read(remote_receipt).get("finished"))
    if status in ("timeout", "provider_failure", "infrastructure_failure", "cancelled") and not final:
        # Allow a later pass to discover the last volume commit after a provider-side termination.
        sf = attempt.get("finished", 0)
        final = bool(sf) and NOW().timestamp() - sf > 600
    save(index, {"cohort":LABEL, "volume":VOLUME, "workspace":account, "id":ident, "status":status,
                 "gpu_seconds":record.get("gpu_seconds"), "diagnostic":record.get("error_tail", record.get("reason")),
                 "remote_checkpoint_files":remote_weights, "collected":pulled,
                 "timestamp": NOW().isoformat(), "finalized":final})


def billing(ws, account):
    now = NOW()
    path = LOCAL / account / "billing" / (now.strftime("%Y%m%dT%H") + ("00" if now.minute < 30 else "30") + "Z.json")
    if path.is_file() and read(path).get("status") == "ok":
        return
    tag = "dec10-overnight-exploratory"
    entries = ws.billing.report(start=datetime(2026, 12, 10, 0, tzinfo=timezone.utc), end=now,
                                tag_names=["study"], resolution="h")
    relevant = []
    for r in entries:
        if r.tags.get("study") == tag or str(r.description).startswith("maxrl-dec10-exploratory-"):
            relevant.append({"object_id":r.object_id,"description":r.description,"environment":r.environment_name,
                             "interval_start":r.interval_start.isoformat(), "tags":r.tags, "usd":str(r.cost),
                             "cost_by_resource":{k:str(v) for k,v in r.cost_by_resource.items()}})
    value = {"cohort":LABEL,"workspace":account,"status":"ok","timestamp":now.isoformat(),
             "full_interval_end":now.replace(minute=0,second=0,microsecond=0).isoformat(),
             "tagged_reported_usd":float(sum((Decimal(r["usd"]) for r in relevant),Decimal(0))),
             "all_workspace_reported_usd":float(sum((r.cost for r in entries),Decimal(0))),
             "currency":"USD","rows":relevant,"billing_granularity":"hour; current interval may not yet appear"}
    save(path,value)
    save(path.parent / "latest.json",value)


def one_account(account):
    import modal
    if os.environ.get("MODAL_PROFILE") != PROFILE[account]:
        raise ValueError("Unexpected collection profile")
    ws = modal.Workspace.from_context().hydrate()
    if ws.name != account:
        raise ValueError("Workspace identity mismatch")
    errors = []
    try:
        billing(ws, account)
    except Exception as err:
        errors.append("billing: " + str(err))
        save(LOCAL/account/"billing/last-error.json",dict(timestamp=NOW().isoformat(),reason=str(err)))
    volume = modal.Volume.from_name(VOLUME,environment_name="main")
    seen = 0
    attempts = {p.stem:read(p) for p in (ROOT/"attempts").glob("*.json")}
    todo = {}
    for ident, attempt in attempts.items():
        if attempt["workspace"] != account or attempt["state"] in ACTIVE:
            continue
        seen += 1
        if not already_collected(LOCAL/account, ident, attempt):
            todo[ident] = attempt
    if todo:
        from modal.exception import NotFoundError
        from modal.types import FileEntryType
        entries = {ident:[] for ident in todo}
        for prefix in ("receipts", "runs"):
            try:
                listing = volume.listdir(prefix, recursive=True)
            except (FileNotFoundError, NotFoundError):
                continue
            for entry in listing:
                if entry.type == FileEntryType.FILE:
                    rel = receipt_paths(entry, PurePosixPath(prefix))
                    if len(rel.parts) >= 3 and rel.parts[1] in entries:
                        entries[rel.parts[1]].append((rel,entry.size))
        for ident, attempt in todo.items():
            try:
                collect_job(volume, account, ident, attempt, entries[ident])
            except Exception as err:
                errors.append(f"{ident}: {err}")
    print(json.dumps(dict(workspace=account,terminal_seen=seen,errors=errors)),flush=True)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", choices=PROFILE)
    args=p.parse_args()
    if args.workspace:
        one_account(args.workspace)
    else:
        import fcntl
        LOCAL.mkdir(exist_ok=True)
        with (LOCAL/".collect.lock").open("a") as guard:
            try:
                fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("Collection already in progress")
            def collect(account):
                env={**os.environ,"MODAL_PROFILE":PROFILE[account],"MODAL_ENVIRONMENT":"main","PYTHONDONTWRITEBYTECODE":"1"}
                return subprocess.run([sys.executable, __file__, "--workspace", account],env=env).returncode
            with ThreadPoolExecutor(max_workers=2) as workers:
                raise SystemExit(max(workers.map(collect,PROFILE)))
