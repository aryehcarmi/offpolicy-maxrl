"""EC2 bootstrap for durable S3 artifacts and an ephemeral local GPU checkout."""

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath


def transfer(*args):
    return subprocess.run(["aws", "s3", *map(str, args), "--only-show-errors"], check=True)


def uri(base, path):
    rel = PurePosixPath(path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("S3 artifact must be relative to the study prefix")
    return base.rstrip("/") + "/" + rel.as_posix()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_verified(base, rel, path, expected):
    if path.is_file() and file_digest(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        transfer("cp", uri(base, rel), temp)
        if file_digest(temp) != expected:
            raise ValueError(f"Incorrect staged hash for {rel}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_object(base, key):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "object.json"
        transfer("cp", uri(base, key), path)
        return json.loads(path.read_text())


def forest(path):
    """Hash a durable checkpoint. Streaming also works for multi-gigabyte weights."""
    return {f.relative_to(path).as_posix(): file_digest(f) for f in path.rglob("*") if f.is_file()}


def remote_key_exists(base, key):
    from urllib.parse import urlsplit

    loc = urlsplit(uri(base, key))
    data = subprocess.check_output(
        [
            "aws",
            "s3api",
            "list-objects-v2",
            "--bucket",
            loc.netloc,
            "--prefix",
            loc.path.lstrip("/"),
            "--max-keys",
            "1",
        ]
    )
    return any(row["Key"] == loc.path.lstrip("/") for row in json.loads(data).get("Contents", []))


def stage_inputs(cfg, req):
    root = Path(cfg["root"])
    base = cfg["s3_workspace"]
    seed = req.get("manifest", {}).get("seed")
    key = req["job"]
    if key != "smoke":
        ready = f"ready/{cfg['lane']}/{key}.json"
        local_dependencies = not remote_key_exists(base, ready)
        if local_dependencies:
            # Same-lane successors reuse their routed parent's immutable input handoff.
            if not seed or not key.startswith("cd-"):
                raise ValueError("Missing S3 transfer receipt")
            ready = f"ready/{cfg['lane']}/cd-{seed}-Fork.json"
        release = read_object(base, ready)
        if (
            release["seed"] != seed
            or release["lane"] != cfg["lane"]
            or (not local_dependencies and release["job"] != key)
        ):
            raise ValueError("Unrelated S3 handoff")
        for rel, digest in release["files"].items():
            uri(base, rel)
            fetch_verified(base, rel, (root.parent if rel.startswith("data/") else root) / rel, digest)
        inputs = req["manifest"]["inputs"]
        if local_dependencies:
            if "parent" in inputs:
                parent = Path(inputs["parent"])
                relative = parent.relative_to(root)
                transfer("sync", uri(base, relative.parent), parent.parent)
                val = Path(inputs["parent_validation"])
                val.parent.mkdir(parents=True, exist_ok=True)
                transfer("cp", uri(base, val.relative_to(root)), val)
            if "count_run" in inputs:
                run = Path(inputs["count_run"])
                transfer(
                    "sync",
                    uri(base, run.relative_to(root)),
                    run,
                    "--exclude",
                    "*",
                    "--include",
                    "manifest.json",
                    "--include",
                    "complete.json",
                    "--include",
                    "schedule-ready.json",
                    "--include",
                    "steps/*/metrics.json",
                )
            if "continuation" in inputs:
                run = Path(inputs["continuation"])
                transfer(
                    "sync",
                    uri(base, run.relative_to(root)),
                    run,
                    "--exclude",
                    "sealed/*",
                    "--exclude",
                    "resume-slots/*",
                    "--exclude",
                    "steps/*/checkpoint/*",
                    "--include",
                    "steps/000032/checkpoint/*",
                )
            if req["manifest"]["arm"] not in ("F32", "F160", "Refresh-once", "Old-probes", "Fork"):
                bank = Path(inputs["bank_root"]) / str(seed)
                transfer("sync", uri(base, bank.relative_to(root)), bank)
    if req["attempt"] > 1:
        restore_attempt(cfg, req)
    # Runtime independently verifies all consumed files and checkpoint identities.


def restore_attempt(cfg, req):
    root = Path(cfg["root"])
    base = cfg["s3_workspace"]
    key = req["job"]
    prefix = f"jobs/{key}"
    job = root / prefix
    job.mkdir(parents=True, exist_ok=True)
    if key.endswith(("-Old-probes", "-Fork")):
        seed = req["manifest"]["seed"]
        role = "old-probes" if key.endswith("-Old-probes") else "candidates"
        remote = f"banks/{seed}/{role}"
        dest = root / remote
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            transfer("sync", uri(base, remote), temp)
            for d in Path(temp).glob("step-*"):
                header = d / "bank.json"
                rows = d / "rows.jsonl"
                if not (header.is_file() and rows.is_file()):
                    continue
                if file_digest(rows) != json.loads(header.read_text())["rows_sha256"]:
                    raise ValueError(f"Corrupt durable bank: {remote}/{d.name}")
                if not (dest / d.name).exists():
                    d.rename(dest / d.name)
    if not remote_key_exists(base, prefix + "/resume.json"):
        # The verified input model remains the recovery point until a complete
        # optimizer step and all its weights have reached object storage.
        return
    receipt = read_object(base, prefix + "/resume.json")
    step = receipt["step"]
    slot = receipt["slot"]
    if type(step) != int or step < 1 or slot not in (0, 1):
        raise ValueError("Invalid durable checkpoint marker")
    transfer("cp", uri(base, prefix + "/manifest.json"), job / "manifest.json")
    from .lag_engine import RunManifest

    if RunManifest(**json.loads((job / "manifest.json").read_text())).key != receipt["manifest_key"] or (
        RunManifest(**req["manifest"]).key != receipt["manifest_key"]
    ):
        raise ValueError("Durable checkpoint belongs to a different manifest")
    steps = job / "steps"
    steps.mkdir(exist_ok=True)
    transfer(
        "sync",
        uri(base, prefix + "/steps"),
        steps,
        "--exclude",
        "*",
        "--include",
        "*/metrics.json",
        "--include",
        "*/checkpoint-sha256.json",
    )
    for d in steps.iterdir():
        if d.name.isdecimal() and int(d.name) > step:
            shutil.rmtree(d)
    current = steps / f"{step:06}"
    metrics = json.loads((current / "metrics.json").read_text())
    hashes = json.loads((current / "checkpoint-sha256.json").read_text())
    if metrics["checkpoint_id"] != receipt["checkpoint_id"] or hashes != receipt["hashes"]:
        raise ValueError("Durable step metadata disagrees with checkpoint receipt")
    for name, sha in hashes.items():
        fetch_verified(base, f"{prefix}/resume-slots/{slot}/{name}", current / "checkpoint" / name, sha)
    # Previously measured validation points refer to these committed states.
    # Future points and any uncommitted endpoint are regenerated from restored state.
    validation = job / "validation"
    transfer(
        "sync", uri(base, prefix + "/validation"), validation, "--exclude", "*", "--include", "??????.json"
    )
    for path in validation.glob("*.json"):
        if path.stem.isdecimal() and int(path.stem) > step:
            path.unlink()
    cfg["_uploaded_step"] = step
    cfg["_active_slot"] = slot


def put_checkpoint_object(base, key, path, sha):
    """Single PUT retains the full SHA-256 for remote verification using HeadObject."""
    from urllib.parse import urlsplit

    loc = urlsplit(uri(base, key))
    if path.stat().st_size > 5 * (1 << 30):
        raise ValueError("Checkpoint file exceeds S3's single PUT size")
    checksum = base64.b64encode(bytes.fromhex(sha)).decode()
    subprocess.run(
        [
            "aws",
            "s3api",
            "put-object",
            "--bucket",
            loc.netloc,
            "--key",
            loc.path.lstrip("/"),
            "--body",
            str(path),
            "--checksum-sha256",
            checksum,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def publish_checkpoint(cfg, key, job):
    prefix = f"jobs/{key}"
    base = cfg["s3_workspace"]
    latest = next(
        (d for d in sorted((job / "steps").glob("[0-9]*"), reverse=True) if (d / "checkpoint").is_dir()), None
    )
    if latest is None:
        return
    step = int(latest.name)
    endpoint = (job / "continuation-ready.json").is_file() or (job / "complete.json").is_file()
    if cfg.get("_uploaded_step") == step and (not endpoint or cfg.get("_endpoint") == step):
        return
    # The trainer retires old weights atomically after each update. Hard links
    # hold this step stable throughout multipart upload, without a second disk copy.
    hashes = json.loads((latest / "checkpoint-sha256.json").read_text())
    metrics = json.loads((latest / "metrics.json").read_text())
    cfg_slot = cfg.get("_active_slot", 1)
    with tempfile.TemporaryDirectory(dir=job, prefix=".upload-") as temp:
        staged = Path(temp)
        try:
            for name in hashes:
                src = latest / "checkpoint" / name
                dst = staged / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(src, dst)
        except FileNotFoundError:
            return
        if cfg.get("_uploaded_step") != step:
            if forest(staged) != hashes:
                raise ValueError("Unverified local checkpoint before upload")
            cfg_slot = 1 - cfg_slot
            for name, sha in hashes.items():
                put_checkpoint_object(base, f"{prefix}/resume-slots/{cfg_slot}/{name}", staged / name, sha)
            # Explicit uploads precede the release marker even if generic
            # heartbeat synchronization raced creation of this step.
            for f in ("metrics.json", "checkpoint-sha256.json"):
                transfer("cp", latest / f, uri(base, f"{prefix}/steps/{step:06}/{f}"))
            receipt = dict(
                step=step,
                slot=cfg_slot,
                checkpoint_id=metrics["checkpoint_id"],
                manifest_key=metrics["manifest_key"],
                hashes=hashes,
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "resume.json"
                path.write_text(json.dumps(receipt))
                transfer("cp", path, uri(base, prefix + "/resume.json"))
            cfg["_uploaded_step"] = step
            cfg["_active_slot"] = cfg_slot
        if endpoint:
            transfer(
                "cp",
                staged,
                uri(base, f"{prefix}/steps/{step:06}/checkpoint/"),
                "--recursive",
            )
            cfg["_endpoint"] = step


def sync_status(cfg, key, attempt):
    ctl = Path(cfg["root"]) / "control" / key / str(attempt)
    for name in ("started.json", "status.json"):
        f = ctl / name
        if f.is_file():
            transfer("cp", f, uri(cfg["s3_workspace"], f"control/{key}/{attempt}/{name}"))


def sync_outputs(cfg, key, attempt, terminal=False):
    root = Path(cfg["root"])
    base = cfg["s3_workspace"]
    job = root / "jobs" / key
    ctl = root / "control" / key / str(attempt)
    if job.exists():
        transfer(
            "sync",
            job,
            uri(base, f"jobs/{key}"),
            "--exclude",
            ".*",
            "--exclude",
            "*/.*",
            "--exclude",
            "complete.json",
            "--exclude",
            "steps/*/checkpoint/*",
            "--exclude",
            "continuation-ready.json",
        )
        publish_checkpoint(cfg, key, job)
        if (job / "continuation-ready.json").is_file() and cfg.get("_endpoint") == 32:
            transfer("cp", job / "continuation-ready.json", uri(base, f"jobs/{key}/continuation-ready.json"))
    # Fork and old-probe jobs write the existing shared bank in addition to their own output.
    if key.endswith(("-Fork", "-Old-probes")):
        seed = key.split("-")[1]
        bank = root / "banks" / seed
        if bank.is_dir():
            transfer("sync", bank, uri(base, f"banks/{seed}"), "--exclude", ".*", "--exclude", "*/.*")
    sync_status(cfg, key, attempt)
    if terminal:
        for f in (job / "complete.json", ctl / "worker.log", ctl / "receipt.json"):
            if f.is_file():
                transfer("cp", f, uri(base, f.relative_to(root)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--payload", required=True)
    p.add_argument("--settings", required=True)
    a = p.parse_args()
    req = json.loads(base64.b64decode(a.payload))
    cfg = json.loads(base64.b64decode(a.settings))
    key = req["job"]
    transfer_start = time.monotonic()
    stage_inputs(cfg, req)
    os.environ["LAG_INPUT_TRANSFER_SECONDS"] = str(time.monotonic() - transfer_start)
    cmd = [
        sys.executable,
        "-m",
        "maxrl.lag_ops_worker",
        "--payload",
        a.payload,
        "--root",
        cfg["root"],
        "--repo",
        cfg["repo"],
    ]
    proc = subprocess.Popen(cmd)
    last_upload = 0.0
    while proc.poll() is None:
        if time.monotonic() - last_upload >= 600:
            try:
                sync_outputs(cfg, key, req["attempt"])
            except subprocess.CalledProcessError:
                # Atomic new checkpoints can retire their predecessor mid-copy.
                # The next sync retries; the terminal transfer must succeed.
                pass
            last_upload = time.monotonic()
        sync_status(cfg, key, req["attempt"])
        time.sleep(15)
    sync_outputs(cfg, key, req["attempt"], True)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
