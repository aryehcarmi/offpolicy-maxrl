"""Deploy with modal deploy -m scripts.lag_ops_modal in each active workspace."""

import json
import os
import sys
from pathlib import Path

import modal

from scripts import modal_countdown as matrix

APP = "maxrl-lag-window-v1"
ROOT = "/countdown/lag-window-v1"
repo = Path(__file__).resolve().parents[1]
app = modal.App(APP, tags={"study": "lag-window-v1"})
volume = modal.Volume.from_name(matrix.VOLUME_NAME)
claims = modal.Dict.from_name(APP + "-claims", create_if_missing=True)
image = matrix.build_image(repo) if modal.is_local() else None


@app.function(
    image=image,
    gpu="A10",
    cpu=(2, 2),
    memory=(16384, 16384),
    volumes={"/countdown": volume},
    timeout=86400,
    scaledown_window=2,
    retries=0,
    single_use_containers=True,
)
def worker(request):
    import base64
    import subprocess

    sys.path.insert(0, str(matrix.REMOTE_REPO / "src"))
    from maxrl.lag_ops_worker import payload_hash, validate_request

    validate_request(request)
    key = (request["job"], request["attempt"])
    token = payload_hash(request)
    if not claims.put(key, (token, modal.current_function_call_id()), skip_if_exists=True):
        prior, call = claims[key]
        if prior != token:
            raise ValueError("Frozen job changed after claim")
        return {"duplicate_of": call}
    env = os.environ.copy()
    # Run with the project's frozen torch/transformers environment. This thin
    # Modal process flushes progress even during a long generation/update.
    encoded = base64.b64encode(json.dumps(request).encode()).decode()
    proc = subprocess.Popen(
        [
            str(matrix.REMOTE_REPO / ".venv/bin/python"),
            "-m",
            "maxrl.lag_ops_worker",
            "--payload",
            encoded,
            "--root",
            ROOT,
            "--repo",
            str(matrix.REMOTE_REPO),
        ],
        env=env,
    )
    while True:
        try:
            code = proc.wait(timeout=30)
            break
        except subprocess.TimeoutExpired:
            volume.commit()
    volume.commit()
    if code:
        raise RuntimeError(f"Worker exited {code}. Inspect durable attempt receipt or log.")
    return {"job": request["job"], "attempt": request["attempt"]}


@app.function(image=image, cpu=1, memory=512, volumes={"/countdown": volume}, timeout=600, retries=0)
def verify_resume(job):
    import hashlib

    base = Path(ROOT) / "jobs" / job / "steps"
    for step in sorted(base.glob("[0-9]*"), reverse=True):
        manifest = step / "checkpoint-sha256.json"
        path = step / "checkpoint"
        if not path.is_dir() or not manifest.exists():
            continue
        hashes = json.loads(manifest.read_text())
        if not any(k.endswith((".bin", ".safetensors")) for k in hashes):
            return None
        if set(hashes) != {f.relative_to(path).as_posix() for f in path.rglob("*") if f.is_file()}:
            return None
        for name, want in hashes.items():
            with (path / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != want:
                    return None
        return hashlib.sha256(manifest.read_bytes()).hexdigest()
    return None


@app.function(image=image, cpu=1, memory=512, volumes={"/countdown": volume}, timeout=900, retries=0)
def verify_source_failure(request, source, cancellation=None, sibling_request=None):
    import hashlib

    manifest = request["manifest"]
    key = request["job"]
    if (
        request["attempt"] != 1
        or manifest["arm"] not in ("Fork", "Old-probes")
        or key != f"cd-{manifest['seed']}-{manifest['arm']}"
    ):
        raise ValueError("Source recovery applies to the initial preparation attempt")
    job = Path(ROOT) / "jobs" / key
    if any((job / "steps").glob("[0-9]*")):
        raise ValueError("Worker advanced beyond initial checkpoint")
    ctl = Path(ROOT) / "control" / key / "1"
    started = json.loads((ctl / "started.json").read_text())
    if cancellation:
        if manifest["arm"] != "Old-probes" or key != cancellation["job"] or not sibling_request:
            raise ValueError("Invalid preventive stop record")
        src_hash, handle_id = claims[key, 1]
        if handle_id != cancellation["handle"] or src_hash != started["request_sha256"]:
            raise ValueError("Provider claim differs from the stop record")
        graph = modal.FunctionCall.from_id(handle_id).get_call_graph()
        if not any(item.function_call_id == handle_id and item.status.name == "TERMINATED" for item in graph):
            raise ValueError("Provider has not confirmed cancellation")
        if (
            sibling_request["code_sha256"] != request["code_sha256"]
            or sibling_request["job"] != f"cd-{manifest['seed']}-Fork"
        ):
            raise ValueError("Preventive stop requires the same code and seed in its failing sibling")
        sibling = Path(ROOT) / "control" / sibling_request["job"] / "1"
        receipt = json.loads((sibling / "receipt.json").read_text())
        h = hashlib.sha256(
            json.dumps(sibling_request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        if receipt["request_sha256"] != h:
            raise ValueError("Wrong reference failure")
        log = (sibling / "worker.log").read_text()
        bank = Path(manifest["inputs"]["bank_root"]) / str(manifest["seed"]) / "old-probes"
        if any(bank.rglob("bank.json")):
            raise ValueError("An old probe batch was already published")
    else:
        receipt = json.loads((ctl / "receipt.json").read_text())
        log = (ctl / "worker.log").read_text()
    if receipt.get("status") not in ("failed", "infra_failure"):
        raise ValueError("No eligible terminal failure")
    if not (
        ("os.link(temp_path, path)" in log or ".hardlink_to(" in log)
        and "PermissionError: [Errno 1] Operation not permitted:" in log
    ):
        raise ValueError("Failure is not the verified Volume hard-link incompatibility")
    checkpoint = Path(manifest["inputs"]["sampler64"])
    run = Path(manifest["inputs"]["source_run"])
    if not checkpoint.is_relative_to("/countdown") or not run.is_relative_to("/countdown"):
        raise ValueError("Checkpoint source outside the mounted volume")
    hashes = source["files"]
    with run.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != hashes["output/run.json"]:
            raise ValueError("Original training run hash changed")
    prefix = "output/checkpoints/step-000064/"
    files = {k[len(prefix) :]: v for k, v in hashes.items() if k.startswith(prefix)}
    if not any(k.endswith((".safetensors", ".bin")) for k in files):
        raise ValueError("Missing source weights")
    if set(files) != {f.relative_to(checkpoint).as_posix() for f in checkpoint.rglob("*") if f.is_file()}:
        raise ValueError("Original checkpoint file list changed")
    for name, want in files.items():
        with (checkpoint / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != want:
                raise ValueError("Original checkpoint content changed")
    identity = json.loads((checkpoint / "maxrl_checkpoint.json").read_text())["checkpoint_id"]
    if identity != f"{source['run_id']}/step-000064":
        raise ValueError("Wrong original sampler identity")
    return {
        "checkpoint_id": identity,
        "checkpoint_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "log_sha256": hashlib.sha256(log.encode()).hexdigest(),
        "cause": "unsupported hard link on mounted filesystem",
        "request_sha256": started["request_sha256"],
        "started": started,
        "cancellation": cancellation,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["submit", "status", "verify-source"])
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--cancellations", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    if args.action == "verify-source":
        if not args.index:
            parser.error("Source verification requires the immutable original source index")
        source = json.loads(args.index.read_text())[str(request["manifest"]["seed"])]
        cancelled, sibling = None, None
        if args.cancellations:
            cancelled = next(
                (r for r in json.loads(args.cancellations.read_text()) if r["job"] == request["job"]), None
            )
            if cancelled:
                sibling = json.loads(
                    (args.request.parent / f"cd-{request['manifest']['seed']}-Fork.1.json").read_text()
                )
        result = modal.Function.from_name(APP, "verify_source_failure").remote(
            request, source, cancelled, sibling
        )
    elif args.action == "submit":
        handle = modal.Function.from_name(APP, "worker").with_options(
            timeout=min(86400, request["timeout_seconds"] + 120)
        )
        result = {"handle": handle.spawn(request).object_id}
    else:
        key = (request["job"], request["attempt"])
        claim = claims.get(key)
        result = {"handle": claim[1] if claim else None}
        prefix = f"lag-window-v1/control/{key[0]}/{key[1]}"
        for name in ("receipt", "status", "started"):
            try:
                result[name] = json.loads(b"".join(volume.read_file(f"{prefix}/{name}.json")))
            except FileNotFoundError:
                continue
        if claim and "receipt" not in result:
            call = modal.FunctionCall.from_id(claim[1])
            try:
                call.get(timeout=0)
                result["alive"] = False
            except modal.exception.InternalFailure:
                result.update(alive=False, infrastructure_failure=True)
                if request["attempt"] == 1:
                    result["verified_checkpoint"] = modal.Function.from_name(APP, "verify_resume").remote(
                        key[0]
                    )
            except TimeoutError:
                result["alive"] = True
            except (
                modal.exception.RemoteError,
                modal.exception.ExecutionError,
                modal.exception.FunctionTimeoutError,
            ):
                result["alive"] = False
            except Exception:
                from scripts.modal_matrix_store import modal_call_running

                result["alive"] = modal_call_running(modal, claim[1])
    print(json.dumps(result))


if __name__ == "__main__":
    main()
