"""Verify each staged Fresh model by streaming its original files from the Modal volume."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from collect import LOCAL, PROFILE, VOLUME, save
from stage_fresh import sha

HERE = Path(__file__).resolve().parent
ART = HERE.parents[3]
SEEDS = {"acarmi": (101, 102, 105), "aryehcarmi": (103, 104)}


def verify(volume, workspace, seed, receipt):
    source = ART / "exports/jobs" / f"cd-{seed}-F32/steps/000032"
    root = f"inputs/lag-window-v1/jobs/cd-{seed}-F32/steps/000032"
    manifest_bytes = (source / "checkpoint-sha256.json").read_bytes()
    expected = json.loads(manifest_bytes)
    checkpoint_id = json.loads((HERE / f"reference/{seed}/reference.json").read_bytes())["baselines"]["F32"]["checkpoint_id"]
    if receipt["checkpoint_id"] != checkpoint_id or receipt["seed"] != seed or receipt["file_hashes"] != expected:
        raise ValueError(f"Wrong project staging receipt for {seed}")
    if b"".join(volume.read_file(root + "/checkpoint-sha256.json")) != manifest_bytes:
        raise ValueError(f"Transferred manifest bytes differ from the local original for {seed}")
    listing = volume.listdir(root + "/checkpoint", recursive=True)
    files = {e.path.strip("/").rsplit("/", 1)[-1]: e for e in listing if e.type.name == "FILE"}
    if sorted(expected) != sorted(files):
        raise ValueError(f"Checkpoint file names differ for {seed}")
    sizes = {}
    for name, digest in sorted(expected.items()):
        local = source / "checkpoint" / name
        size = local.stat().st_size
        if local.name != name or files[name].size != size:
            raise ValueError(f"File size differs for {seed} {name}")
        state = hashlib.sha256()
        n = 0
        for part in volume.read_file(root + "/checkpoint/" + name):
            state.update(part)
            n += len(part)
        if n != size or state.hexdigest() != digest:
            raise ValueError(f"Remote file digest differs for {seed} {name}")
        sizes[name] = n
    result = dict(verified=True, seed=seed, workspace=workspace, source_job=f"cd-{seed}-F32", baseline_arm="F32",
                  cohort="added Dec 10, exploratory", checkpoint_id=checkpoint_id,
                  volume=VOLUME, checkpoint_path=root+"/checkpoint", file_hashes=expected,
                  manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), file_bytes=sizes,
                  total_bytes=sum(sizes.values()), verification="full SHA-256 of every remote file",
                  verified_at=datetime.now(timezone.utc).isoformat())
    save(LOCAL / workspace / "staged-controls" / f"{seed}-F32.json",result)
    print(f"Verified {seed} on {workspace}: {len(sizes)} files, {sum(sizes.values())} bytes", flush=True)


def run_workspace(account, wait_until):
    import modal
    if os.environ.get("MODAL_PROFILE") != PROFILE[account] or modal.Workspace.from_context().hydrate().name != account:
        raise ValueError("Wrong authorized Modal workspace")
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    pending = set(SEEDS[account])
    while pending:
        for seed in sorted(pending):
            existing = LOCAL / account / "staged-controls" / f"{seed}-F32.json"
            if existing.exists() and json.loads(existing.read_bytes()).get("verified"):
                pending.remove(seed)
                continue
            path = f"inputs/lag-window-v1/jobs/cd-{seed}-F32/steps/000032/staging-receipt.json"
            try:
                receipt = json.loads(b"".join(volume.read_file(path)))
            except (FileNotFoundError, modal.exception.NotFoundError):
                continue
            verify(volume, account, seed, receipt)
            pending.remove(seed)
        if pending:
            if time.time() >= wait_until:
                raise TimeoutError(f"Upload receipts not available for {sorted(pending)} in {account}")
            time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", choices=SEEDS)
    parser.add_argument("--wait-until", type=float, required=True)
    args=parser.parse_args()
    if args.workspace:
        run_workspace(args.workspace,args.wait_until)
    else:
        def run(account):
            env={**os.environ,"MODAL_PROFILE":PROFILE[account],"MODAL_ENVIRONMENT":"main","PYTHONDONTWRITEBYTECODE":"1"}
            return subprocess.run([sys.executable,__file__,"--workspace",account,"--wait-until",str(args.wait_until)],env=env).returncode
        with ThreadPoolExecutor(max_workers=2) as pool:
            raise SystemExit(max(pool.map(run,SEEDS)))
