"""Copy completed B batches to the Mac and publish seed readiness after bytewise verification."""
import argparse
import concurrent.futures
import datetime as dt
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import modal

LABEL = "added Dec 10, exploratory"
HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parents[3]
OVERNIGHT = HERE.parents[1]
PROJECT = ARTIFACTS.parent
PROFILE = {101:"acarmi", 102:"acarmi", 103:"profile-secondary", 104:"profile-secondary", 105:"acarmi"}
DEADLINE = dt.datetime.fromisoformat("2026-12-10T03:30:00-05:00").timestamp()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_once(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Conflicting immutable local file: {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def sync_step(volume, seed, step, available, source):
    prefix = f"banks/B/{seed}/candidates/step-{step:06}"
    local = OVERNIGHT / prefix
    if any(f"{prefix}/{item}" not in available for item in ("bank.json", "rows.jsonl")):
        return False
    if (local / "bank.json").exists():
        bank = json.loads((local / "bank.json").read_bytes())
        if sha(local / "rows.jsonl") != bank["rows_sha256"]:
            raise ValueError("Previously downloaded batch changed")
        return True
    info = b"".join(volume.read_file(f"{prefix}/bank.json"))
    m = json.loads(info)
    expected = (seed, step, source["parent_id"], "candidates", "B", LABEL)
    found = (m["seed"], m["global_step"], m["checkpoint_id"], m["role"],
             m["origin"]["candidate_set"], m["origin"]["cohort"])
    if found != expected:
        raise ValueError(f"Invalid set B identity at {prefix}")
    ids = hashlib.sha256(json.dumps(m["puzzle_ids"],separators=(",",":")).encode()).hexdigest()
    if ids != source["prompt_hashes"][str(step)]:
        raise ValueError(f"Invalid prompt IDs at {prefix}")
    raw = b"".join(volume.read_file(f"{prefix}/rows.jsonl"))
    if hashlib.sha256(raw).hexdigest() != m["rows_sha256"] or len(raw.splitlines()) != 256:
        raise ValueError(f"Row checksum/count mismatch at {prefix}")
    write_once(local / "rows.jsonl", raw)
    write_once(local / "bank.json", info)
    return True


def collect(volume, seed, source):
    prefix = f"banks/B/{seed}"
    parent = OVERNIGHT / prefix
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / ".collector.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            files = volume.listdir(prefix, recursive=True)
        except (FileNotFoundError, modal.exception.NotFoundError):
            return dict(seed=seed, downloaded_steps=0, verified=False)
        available = {item.path.lstrip("/"):item for item in files}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            completed = sum(pool.map(lambda step: sync_step(volume, seed, step, available, source),
                                     range(97,129)))
        times = []
        for i in range(4):
            key = f"{prefix}/shard-{i}.json"
            if key in available:
                write_once(OVERNIGHT / key, b"".join(volume.read_file(key)))
                times.append(int(available[key].mtime))
        if len(times) != 4 or completed != 32:
            return dict(seed=seed, downloaded_steps=completed, completed_shards=len(times), verified=False)
        ready = parent / "ready.json"
        if not ready.exists():
            repo = PROJECT / "offpolicy-maxrl"
            release = Path((ARTIFACTS / "controller/release.path").read_text().strip())
            env = {**os.environ,"PYTHONPATH":str(release / "src"),"PYTHONDONTWRITEBYTECODE":"1"}
            subprocess.run([str(repo / ".venv/bin/python"),str(HERE / "generate.py"),
                            "--verify","--seed",str(seed),"--source-root",str(repo),
                            "--output-root",str(OVERNIGHT)],env=env,check=True)
        raw = ready.read_bytes()
        remote_path = f"{prefix}/ready.json"
        try:
            published = b"".join(volume.read_file(remote_path))
        except (FileNotFoundError, modal.exception.NotFoundError):
            with volume.batch_upload(force=False) as batch:
                batch.put_file(ready, remote_path)
            published = b"".join(volume.read_file(remote_path))
        if raw != published:
            raise ValueError("Published readiness receipt and verified bytes differ")
        available_at = dt.datetime.fromtimestamp(max(times),dt.timezone.utc)
        return dict(seed=seed, downloaded_steps=32, completed_shards=4, verified=True,
                    last_shard_finished=available_at.isoformat(),
                    ready_before_0330=available_at.timestamp()<=DEADLINE,
                    receipt_sha256=hashlib.sha256(raw).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,nargs="+",required=True,choices=tuple(PROFILE))
    seeds=p.parse_args().seed
    if any(PROFILE[s]!=os.environ.get("MODAL_PROFILE") for s in seeds):
        raise ValueError("Seed is unavailable on this approved profile")
    meta=json.loads((HERE/"source-fingerprints.json").read_bytes())
    vol=modal.Volume.from_name("dec10-overnight-exploratory-v1",environment_name="main")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(seeds)) as pool:
        results=list(pool.map(lambda seed:collect(vol,seed,meta[str(seed)]),seeds))
    for record in results:
        record["checked_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        folder = OVERNIGHT / "banks/B" / str(record["seed"])
        with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as f:
            tmp = Path(f.name)
            try:
                json.dump(record, f, sort_keys=True)
                f.write("\n")
                f.close()
                tmp.replace(folder / "collection.json")
            finally:
                tmp.unlink(missing_ok=True)
    print(json.dumps(results,sort_keys=True),flush=True)


if __name__=="__main__":
    main()
