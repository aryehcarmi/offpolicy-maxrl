"""Check or submit two single-attempt Count tuning runs in a dedicated Modal deployment."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

from tools.exploratory_count.worker import APP, PRICE, RATES, SOURCE, validate_inputs

REPO = Path(__file__).resolve().parents[2]
REMOTE = Path("/opt/offpolicy-maxrl")
MOUNT = Path("/exploratory")
PROFILE = "second-modal"
WORKSPACE = "aryehcarmi"
SHARD_PATCH = "modal-shard-writer.patch"
TRAINER_COMMIT = "c9b38ed74f27b4d40decf8938b02daa7bd5a24de"
FILES = ("launch.py", "worker.py", "diagnostics.py", SHARD_PATCH)
RECEIPTS = REPO.parent / "lag-window-artifacts/analysis/exploratory-count/launch"


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def identity(job, call_id, code):
    return dict(job=job, call_id=call_id, method="count", seed=17, lr=RATES[job], source_commit=SOURCE,
                tooling_sha256=code, profile=PROFILE, workspace=WORKSPACE, app=APP, volume=APP)


def read_claim(volume, job):
    try:
        return json.loads(b"".join(volume.read_file(f"claims/{job}.json")))
    except FileNotFoundError:
        return None


def run_remote(job, code, volume, claims):
    import modal
    if job not in RATES:
        raise ValueError("Unknown exploratory tuning request")
    record = identity(job, modal.current_function_call_id(), code)
    prior = read_claim(volume, job)
    if prior:
        return {"already_claimed": prior["call_id"]}
    if not claims.put(job, record, skip_if_exists=True):
        return {"already_claimed": claims[job]["call_id"]}
    with volume.batch_upload(force=False) as batch:
        batch.put_file(io.BytesIO(json.dumps(record).encode()), f"claims/{job}.json")
    volume.reload()
    run_dir = MOUNT / job
    run_dir.mkdir(exist_ok=False)
    status = {**record, "status": "running", "started_at": utc()}
    policy_output = run_dir / "output"
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
        if gpu.strip() not in {"NVIDIA A10", "NVIDIA A10G"}:
            raise ValueError(f"Unexpected GPU: {gpu.strip()}")
        status["gpu"] = gpu.strip()
        atomic_json(run_dir / "status.json", {**status, "updated_at": utc()})
        volume.commit()
        command = [str(REMOTE / ".venv/bin/python"), "-m", "tools.exploratory_count.worker",
                   job, "--out", str(policy_output)]
        with subprocess.Popen(command, cwd=REMOTE, env={**os.environ, "PYTHONPATH":str(REMOTE)}) as child:
            while True:
                try:
                    rc = child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    atomic_json(run_dir / "status.json", {**status, "updated_at": utc()})
                    volume.commit()
                    continue
                if rc != 0:
                    raise subprocess.CalledProcessError(rc, command)
                break
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:500]}")
        raise
    else:
        status["status"] = "complete"
    finally:
        atomic_json(run_dir / "status.json", {**status, "updated_at": utc()})
        volume.commit()
    return status


def archive_checkout(stage):
    archive = subprocess.check_output(
        ["git", "archive", SOURCE, "src/maxrl", "configs/tune.json", "pyproject.toml", "uv.lock"], cwd=REPO)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tf:
        tf.extractall(stage, filter="data")
    if (stage / "configs/tune.json").read_bytes() != (REPO / "configs/tune.json").read_bytes():
        raise ValueError("Original tuning config changed")


def frozen_checkout(stage):
    archive_checkout(stage)
    # train() exclusively creates its output directory. Use atomic rename for
    # its shards on Modal while retaining no-clobber hard links for other callers.
    subprocess.run(["git", "apply", "--no-index", str(Path(__file__).with_name(SHARD_PATCH))],
                   cwd=stage, check=True)
    tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", TRAINER_COMMIT, "src/maxrl", "configs/tune.json",
         "pyproject.toml", "uv.lock"], cwd=REPO)
    expected = {}
    for entry in tracked.decode().rstrip("\0").split("\0"):
        info, key = entry.split("\t", 1)
        expected[key] = info.split()[2]
    observed = {}
    for path in stage.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            observed[path.relative_to(stage).as_posix()] = hashlib.sha1(
                f"blob {len(data)}\0".encode() + data).hexdigest()
    if observed != expected:
        raise ValueError("Packaged training source differs from its recorded commit")


def tooling_digest():
    h = hashlib.sha256()
    for name in FILES:
        h.update(name.encode() + b"\0" + (Path(__file__).parent / name).read_bytes() + b"\0")
    return h.hexdigest()


def build_image(stage):
    import modal
    assert stage.is_dir()
    base = str(REMOTE)
    config = json.loads((stage / "configs/tune.json").read_bytes())
    fetch = ("from huggingface_hub import snapshot_download\n"
             f"snapshot_download({config['model']!r}, revision={config['revision']!r}, "
             "allow_patterns=['*.safetensors', '*.json', '*.txt', '*.jinja'])")
    image = (modal.Image.from_registry("python:3.12.3-slim-bookworm").pip_install("uv==0.13.4")
             .workdir(base)
             .add_local_file(stage/"pyproject.toml", base+"/pyproject.toml", copy=True)
             .add_local_file(stage/"uv.lock", base+"/uv.lock", copy=True)
             .run_commands("uv sync --frozen --all-extras --no-install-project --no-cache")
             .dockerfile_commands("RUN " + json.dumps([base+"/.venv/bin/python", "-c", fetch]))
             .env({"HF_HUB_OFFLINE":"1", "PYTHONUNBUFFERED":"1", "PYTHONPATH":base})
             .add_local_dir(stage/"src/maxrl", base+"/src/maxrl", copy=True)
             .run_commands("uv sync --frozen --all-extras --no-cache"))
    for path in ("data/manifest.json", "data/train.jsonl", "data/validation.jsonl"):
        image = image.add_local_file(REPO/path, str(REMOTE/path))
    image = image.add_local_file(stage/"configs/tune.json", str(REMOTE/"configs/tune.json"))
    for name in FILES:
        image = image.add_local_file(Path(__file__).parent/name, str(REMOTE/"tools/exploratory_count"/name))
    return image


def build_app(stage, code):
    import modal
    image = build_image(stage)
    app = modal.App(APP, tags={"study":"count-exploratory-tuning-v1"})
    volume = modal.Volume.from_name(APP, create_if_missing=True)
    @app.function(name="run_"+code[:16], image=image, serialized=True, gpu="A10",
                  cpu=(2,2), memory=(16384,16384), volumes={str(MOUNT):volume}, timeout=86400,
                  retries=0, single_use_containers=True, max_containers=2, scaledown_window=2)
    def train_one(job):
        import modal
        from tools.exploratory_count.launch import run_remote
        from tools.exploratory_count.worker import APP
        return run_remote(job, code, modal.Volume.from_name(APP),
                          modal.Dict.from_name(APP+"-claims", create_if_missing=True))
    return app, train_one, volume


def submit(app, fn, volume, code):
    import modal
    if os.environ.get("MODAL_PROFILE") != PROFILE or modal.Workspace.from_context().hydrate().name != WORKSPACE:
        raise ValueError(f"Select the original {WORKSPACE} workspace with MODAL_PROFILE={PROFILE}")
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    with (RECEIPTS / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if all((RECEIPTS / f"{job}.json").is_file() for job in RATES):
            for job in RATES:
                print((RECEIPTS / f"{job}.json").read_text(),flush=True)
            return
        try:
            handle = modal.Function.from_name(APP, "run_"+code[:16]).hydrate()
        except modal.exception.NotFoundError:
            app.deploy()
            handle = modal.Function.from_name(APP, "run_"+code[:16]).hydrate()
        for job in RATES:
            output = RECEIPTS / f"{job}.json"
            if output.is_file():
                continue
            prior = read_claim(volume, job)
            if prior:
                if prior != identity(job, prior["call_id"], code):
                    raise ValueError(f"Existing lifetime claim differs for {job}")
                call_id = prior["call_id"]
            else:
                call_id = handle.spawn(job).object_id
            receipt = {**identity(job, call_id, code), "submitted_at":utc()}
            atomic_json(output, receipt)
            print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check","submit"))
    args = parser.parse_args()
    validate_inputs(REPO)
    code = tooling_digest()
    with TemporaryDirectory(prefix="count-tuning-") as stage:
        path = Path(stage)
        frozen_checkout(path)
        app, fn, volume = build_app(path, code)
        if args.action == "check":
            print(json.dumps(dict(app=APP,source=SOURCE,jobs=RATES,hourly_usd=PRICE,tooling_sha256=code)))
        else:
            submit(app, fn, volume, code)


if __name__ == "__main__":
    main()
