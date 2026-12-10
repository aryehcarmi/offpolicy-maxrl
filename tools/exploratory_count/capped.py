"""Two smoke-gated capped Count trials on the exploratory Volume."""
import argparse
import errno
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from tools.exploratory_count import launch
from tools.exploratory_count.worker import PRICE, validate_inputs, validate_output

APP = "countdown-count-cap-seed17-v1"
VOLUME = launch.APP
RATES = {"count-cap-seed17-lr-9e-6": 9e-6, "count-cap-seed17-lr-3e-6": 3e-6}
PREFIX = "count-cap"
RECEIPTS = launch.RECEIPTS.parent.parent / "exploratory-count-cap/launch"
GATE = launch.RECEIPTS.parent / "november-parity-smoke.json"
FILES = ("capped.py", "cap_diagnostics.py", "parity_smoke.py")


def tooling_digest():
    digest = hashlib.sha256()
    for name in (*launch.FILES, *FILES):
        digest.update(name.encode() + b"\0" + Path(__file__).with_name(name).read_bytes() + b"\0")
    return digest.hexdigest()


def staged_source_sha256(stage):
    src = stage / "src/maxrl"
    digest = hashlib.sha256()
    for path in sorted(src.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(src).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def build_image(stage):
    image = launch.build_image(stage)
    for name in FILES:
        image = image.add_local_file(Path(__file__).with_name(name),
                                     str(launch.REMOTE / "tools/exploratory_count" / name))
    return image


def verify_gate(receipt, code, staged_sha):
    expected = dict(protocol="november-seed17-count-first-update-v1", result="passed",
                    source=launch.SOURCE, trainer_commit=launch.TRAINER_COMMIT, workspace=launch.WORKSPACE,
                    volume=VOLUME, seed=17, method="count", lr=1e-6, optimizer_updates=1,
                    validation_n=1024, training_n=256, tooling_sha256=code)
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("One-update November parity receipt does not match this training image")
    if receipt.get("staged_source_sha256", staged_sha) != staged_sha:
        raise ValueError("Smoke tested different staged training source")
    norm = receipt.get("gradient_norm")
    if type(norm) not in (int, float) or not math.isfinite(norm):
        raise ValueError("Smoke did not record a finite gradient norm")
    proofs = receipt.get("sha256")
    if not isinstance(proofs, dict) or not proofs or not all(
            isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x) for x in proofs.values()):
        raise ValueError("Smoke did not verify its durable output")


def identity(job, call_id, code, staged_sha):
    return dict(job=job, call_id=call_id, method="count_cap", seed=17, lr=RATES[job], cap=2.0,
                source_commit=launch.SOURCE, trainer_commit=launch.TRAINER_COMMIT, tooling_sha256=code,
                staged_source_sha256=staged_sha, profile=launch.PROFILE, workspace=launch.WORKSPACE,
                app=APP, volume=VOLUME)


def run_training(job, output):
    from maxrl.config import Runtime, load_config
    from maxrl.estimators import CAP
    from maxrl.train import train
    from tools.exploratory_count.cap_diagnostics import instrument_weights

    validate_inputs(launch.REMOTE)
    config = load_config(launch.REMOTE / "configs/tune.json", method="count_cap", lr=RATES[job])
    if CAP != 2.0 or config.seed != 17:
        raise ValueError("Capped trial differs from the frozen method or seed")
    runtime = Runtime(device="cuda", dtype="float32", generation_batch=8, score_batch=1, hourly_usd=PRICE)
    with instrument_weights(output, method=config.method):
        train(config, runtime, launch.REMOTE / "data/manifest.json", output)
    validate_output(output)


def retryable(failure, output):
    # train() records target_step zero both before and immediately after its
    # first optimizer update. Only these phases unambiguously precede SGD.
    if failure.get("target_step") != 0 or failure.get("phase") not in {
        "load_policy", "validation", "sampler_refresh", "training_generation", "save_responses"
    }:
        return False
    if ((output / "step-length.jsonl").exists()
            or (output / "responses/weights-000001.csv").exists()):
        return False
    if failure["type"] in {"TimeoutError", "ConnectionResetError", "ConnectionAbortedError",
                           "BrokenPipeError", "ConnectionRefusedError"}:
        return True
    if failure["type"] in {"OSError", "PermissionError"}:
        err = re.search(r"\[Errno (\d+)\]", failure.get("message", ""))
        return bool(err and int(err[1]) in {errno.EIO, errno.ESTALE, errno.ENOSPC, errno.EDQUOT,
                                            errno.ENOTCONN, errno.ETIMEDOUT, errno.ECONNRESET,
                                            errno.EPIPE, errno.EPERM, errno.EACCES})
    return False


def read_claim(volume, job):
    try:
        return json.loads(b"".join(volume.read_file(f"{PREFIX}/claims/{job}.json")))
    except FileNotFoundError:
        return None


def run_remote(job, gate, code, staged_sha, volume, claims, call_id):
    verify_gate(gate, code, staged_sha)
    record = identity(job, call_id, code, staged_sha)
    previous = read_claim(volume, job)
    if previous:
        return {"already_claimed": previous["call_id"]}
    if not claims.put(job, record, skip_if_exists=True):
        return {"already_claimed": claims[job]["call_id"]}
    with volume.batch_upload(force=False) as batch:
        batch.put_file(io.BytesIO(json.dumps(record).encode()), f"{PREFIX}/claims/{job}.json")
    volume.reload()
    base = launch.MOUNT / PREFIX / job
    base.mkdir(parents=True, exist_ok=False)
    status = dict(**record, started_at=launch.utc(), status="running", attempt=1)

    def publish():
        status["updated_at"] = launch.utc()
        launch.atomic_json(base / "status.json", status)
        volume.commit()

    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
        if gpu not in {"NVIDIA A10", "NVIDIA A10G"}:
            raise ValueError(f"Unexpected GPU: {gpu}")
        status["gpu"] = gpu
        for attempt in (1, 2):
            status["attempt"] = attempt
            publish()
            directory = base / f"attempt-{attempt}"
            directory.mkdir()
            output = directory / "output"
            cmd = [str(launch.REMOTE / ".venv/bin/python"), "-m", "tools.exploratory_count.capped",
                   "worker", job, "--out", str(output)]
            with subprocess.Popen(cmd, cwd=launch.REMOTE) as child:
                while child.poll() is None:
                    try:
                        child.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        publish()
            if child.returncode == 0:
                status["status"] = "complete"
                break
            path = output / "failure.json"
            failure = json.loads(path.read_bytes()) if path.is_file() else {
                "type": "WorkerExit", "message": f"Exited with code {child.returncode}; failure phase unknown"}
            status.setdefault("attempt_failures", {})[str(attempt)] = failure
            if attempt == 1 and retryable(failure, output):
                continue
            status["failure"] = failure
            raise subprocess.CalledProcessError(child.returncode, cmd)
    except BaseException as exc:
        status["status"] = "failed"
        status.setdefault("failure", {"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        publish()
    return status


def submit(stage, receipt):
    import modal

    code = tooling_digest()
    staged_sha = staged_source_sha256(stage)
    verify_gate(receipt, code, staged_sha)
    if os.environ.get("MODAL_PROFILE") != launch.PROFILE or modal.Workspace.from_context().hydrate().name != launch.WORKSPACE:
        raise ValueError("Choose the verified experimental Modal profile")
    image = build_image(stage)
    volume = modal.Volume.from_name(VOLUME)
    app = modal.App(APP, tags={"study": "count-cap-seed17-v1"})
    fname = "train_" + code[:16]

    @app.function(name=fname, image=image, serialized=True, gpu="A10", cpu=(2,2), memory=(16384,16384),
                  timeout=86400, retries=0, max_containers=2, single_use_containers=True,
                  scaledown_window=2, volumes={str(launch.MOUNT): volume})
    def train_trial(job, gate):
        import modal
        from tools.exploratory_count.capped import APP, VOLUME, run_remote
        return run_remote(job, gate, code, staged_sha, modal.Volume.from_name(VOLUME),
                          modal.Dict.from_name(APP + "-claims", create_if_missing=True),
                          modal.current_function_call_id())

    RECEIPTS.mkdir(parents=True, exist_ok=True)
    with (RECEIPTS / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        handle = None
        for job in RATES:
            local = RECEIPTS / (job + ".json")
            prior = read_claim(volume, job)
            saved = json.loads(local.read_bytes()) if local.is_file() else None
            known = prior or saved
            if known:
                binding = identity(job, known["call_id"], code, staged_sha)
                if any(known.get(k) != v for k,v in binding.items()):
                    raise ValueError(f"Existing {job} claim differs from the authorized trial")
                if saved and all(saved.get(k)==v for k,v in binding.items()):
                    print(json.dumps(saved), flush=True)
                    continue
            else:
                if handle is None:
                    try:
                        handle = modal.Function.from_name(APP, fname).hydrate()
                    except modal.exception.NotFoundError:
                        app.deploy()
                        handle = modal.Function.from_name(APP, fname).hydrate()
                binding = identity(job, handle.spawn(job, receipt).object_id, code, staged_sha)
            record = {**binding, "submitted_at": launch.utc()}
            launch.atomic_json(local, record)
            print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    host = sub.add_parser("submit")
    host.add_argument("--smoke-receipt", type=Path, default=GATE)
    worker = sub.add_parser("worker")
    worker.add_argument("job", choices=RATES)
    worker.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "worker":
        run_training(args.job, args.out)
        return
    validate_inputs(launch.REPO)
    with TemporaryDirectory(prefix="capped-count-") as tmp:
        stage = Path(tmp)
        launch.frozen_checkout(stage)
        submit(stage, json.loads(args.smoke_receipt.read_bytes()))


if __name__ == "__main__":
    main()
