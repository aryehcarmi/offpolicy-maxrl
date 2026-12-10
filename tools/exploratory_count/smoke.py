"""One optimizer update on the exploratory Volume, isolated from study run claims."""
import argparse
from datetime import datetime, timezone
import errno
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import traceback

from tools.exploratory_count import launch


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def one_update(scratch, original):
    from maxrl.config import Runtime, load_config
    from maxrl.schema import read_responses
    from maxrl.train import train
    from tools.exploratory_count.diagnostics import instrument

    repo = launch.REMOTE
    launch.validate_inputs(repo)
    manifest = {"version": 1, "panels": {}}
    for split, count in (("train", 4), ("validation", 1)):
        shard = scratch / (split + ".jsonl")
        with (repo / "data" / shard.name).open("rb") as f:
            shard.write_bytes(b"".join(islice(f, count)))
        manifest["panels"][split] = dict(file=shard.name, count=count, sha256=sha(shard))
    manifest_path = scratch / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    cfg = load_config(repo / "configs/tune.json", updates=1, lr=1e-6, prompts_per_step=4,
                      validation_samples=1, eval_every=1)
    out = scratch / "output"
    try:
        with instrument(out):
            train(cfg, Runtime(device="cuda", dtype="float32", generation_batch=8, score_batch=1),
                  manifest_path, out)
    except PermissionError as exc:
        failure = json.loads((out / "failure.json").read_bytes())
        if (not original or exc.errno != errno.EPERM or failure["phase"] != "validation"
                or failure["target_step"] != 0 or Path(exc.filename2 or "").name != "validation-000000.jsonl"
                or not any("os.link(" in (f.line or "") for f in traceback.extract_tb(exc.__traceback__))):
            raise
        return {"result": "reproduced", "phase": "validation", "step": 0, "operation": "os.link",
                "errno": exc.errno, "file": Path(exc.filename2).name}
    if original:
        raise RuntimeError("The archived writer unexpectedly passed on the mounted Volume")

    events = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    if [(e["split"], e["step"]) for e in events] != [("validation", 0), ("train", 1), ("validation", 1)]:
        raise ValueError("Incomplete smoke trajectory")
    if len((out / "step-length.jsonl").read_text().splitlines()) != 1:
        raise ValueError("Expected one optimizer diagnostic")
    digests = {}
    for name, count in (("validation-000000", 1), ("train-000001", 32), ("validation-000001", 1)):
        key = "responses/" + name + ".jsonl"
        if len(list(read_responses(out / key))) != count:
            raise ValueError(f"Unexpected smoke shard size: {key}")
        digests[key] = sha(out / key)
    for key in ("step-length.jsonl", "metrics.jsonl", "checkpoints/step-000001/maxrl_checkpoint.json"):
        digests[key] = sha(out / key)
    return {"result": "passed", "optimizer_updates": 1, "sha256": digests,
            "gradient_norm": events[1]["gradient_norm"]}


def mounted_run(original):
    import modal
    volume = modal.Volume.from_name(launch.APP)
    try:
        with TemporaryDirectory(prefix="write-smoke-", dir=launch.MOUNT) as tmp:
            cmd = [str(launch.REMOTE / ".venv/bin/python"), "-m", "tools.exploratory_count.smoke",
                   "original" if original else "fixed", "--worker-dir", tmp]
            child = subprocess.run(cmd, cwd=launch.REMOTE, stdout=subprocess.PIPE, text=True, check=True)
            result = json.loads(child.stdout.splitlines()[-1])
            volume.commit()
            volume.reload()
            for key, expected in result.get("sha256", {}).items():
                if sha(Path(tmp) / "output" / key) != expected:
                    raise ValueError(f"Smoke artifact changed after Volume reload: {key}")
            return result
    finally:
        volume.commit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("writer", choices=("original", "fixed"))
    parser.add_argument("--worker-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    original = args.writer == "original"
    if args.worker_dir is not None:
        if args.worker_dir.parent != launch.MOUNT or not args.worker_dir.name.startswith("write-smoke-"):
            raise ValueError("Worker output must be in its own smoke directory")
        print(json.dumps(one_update(args.worker_dir, original)))
        return

    import modal
    if (os.environ.get("MODAL_PROFILE") != launch.PROFILE
            or modal.Workspace.from_context().hydrate().name != launch.WORKSPACE):
        raise ValueError("Smoke requires the workspace that owns the exploratory Volume")
    with TemporaryDirectory(prefix="count-write-smoke-") as tmp:
        stage = Path(tmp)
        (launch.archive_checkout if original else launch.frozen_checkout)(stage)
        image = launch.build_image(stage).add_local_file(Path(__file__),
                      str(launch.REMOTE / "tools/exploratory_count/smoke.py"))
        app = modal.App("exploratory-response-write-smoke")
        probe = app.function(image=image, gpu="A10", cpu=(2, 2), memory=(16384, 16384), timeout=1200,
                             retries=0, serialized=True, volumes={str(launch.MOUNT): modal.Volume.from_name(launch.APP)})(mounted_run)
        started = datetime.now(timezone.utc).isoformat()
        with modal.enable_output(), app.run():
            result = probe.remote(original)
        result.update(writer=args.writer, source=launch.SOURCE, workspace=launch.WORKSPACE, volume=launch.APP,
                      tooling_sha256=launch.tooling_digest(), started_at=started,
                      verified_at=datetime.now(timezone.utc).isoformat())
        if args.receipt is not None:
            launch.atomic_json(args.receipt, result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
