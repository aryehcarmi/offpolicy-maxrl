"""Run one-GPU exact permutation rescoring from an existing Sorting run kit."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

from worker import digest_json

HERE = Path(__file__).resolve().parent
ARMS = ("C", "Fresh", "SNIS", "M-match", "Oracle-match", "Oracle-shuffle")
VOLUME = "countdown-maxrl"


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
        temp = Path(tmp.name)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def volume_json(volume, key):
    return json.loads(b"".join(volume.read_file("lag-window-v1/" + key)))


def final_binding(volume, job, manifest):
    try:
        endpoint = volume_json(volume, f"jobs/{job}/complete.json")
    except FileNotFoundError:
        return None
    identity = f"lag-window-v1/{digest_json(manifest)}/step-000064"
    if (endpoint["step"], endpoint["manifest_key"], endpoint["checkpoint_id"], endpoint["checkpoint"]) != (
        64, digest_json(manifest), identity, "steps/000064/checkpoint"
    ):
        raise ValueError(f"{job} has a different checkpoint or manifest")
    inventory = volume_json(volume, f"jobs/{job}/steps/000064/checkpoint-sha256.json")
    return digest_json(inventory)


def check_result(result, scope):
    rows = result["rows"]
    if (result["job"] != scope["job"] or result["update"] != 64 or
            result["seed"] != scope["seed"] or result["arm"] != scope["arm"] or
            result["checkpoint_inventory_sha256"] != scope["inventory_sha"] or
            result["checkpoint_id"] != f"lag-window-v1/{scope['manifest_key']}/step-000064" or
            result["validation_panel_sha256"] != scope["panel_sha"] or result["assignments"] != 768 or
            len(rows) != 128 or len({r["puzzle_id"] for r in rows}) != 128):
        raise ValueError("Result does not bind all 128 validation puzzles to the expected checkpoint")
    for row in rows:
        vals = row["sorted_values"]
        if (len(vals) != 3 or vals != sorted(set(vals)) or row["puzzle_id"] != "sort-" + "-".join(map(str, vals))
                or len(row["probabilities"]) != 6 or any(not 0 <= p <= 1 for p in row["probabilities"])):
            raise ValueError("Invalid six-assignment result")
    mean = statistics.fmean(p for r in rows for p in r["probabilities"])
    if not math.isclose(result["mean_exact_solve_probability"], mean, rel_tol=0, abs_tol=1e-14):
        raise ValueError("Incorrect 768-assignment mean")
    return mean


def run_worker(payload):
    import json
    import os
    import subprocess

    proc = subprocess.run(
        ["/opt/offpolicy-maxrl/.venv/bin/python", "/opt/sorting-rescore/worker.py"],
        input=json.dumps(payload), text=True, stdout=subprocess.PIPE, check=True,
        env={**os.environ, "PYTHONPATH":"/opt/offpolicy-maxrl/src:/opt/offpolicy-maxrl", "HF_HUB_OFFLINE":"1"},
    )
    return json.loads(proc.stdout)


def save_table(out, summary):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(("seed", "arm", "update", "status", "validation_sets", "assignments", "mean_exact_solve_probability"))
    for (seed, arm), value in summary.items():
        writer.writerow((seed, arm, 64, "pending" if value is None else "scored",
                         "" if value is None else 128, "" if value is None else 768, "" if value is None else value))
    atomic(out / "permutation-means.csv", stream.getvalue().encode())


def run(kit, out, *, check_only=False):
    info = read(kit / "kit.json")
    lane = read(kit / "workspace/controller/config.json")["lanes"]["m3"]
    if lane["provider"] != "modal" or not lane["profile"] or lane["code_sha256"] != info["releases"]["modal"]:
        raise ValueError("Expected this kit's registered native Sorting Modal lane")
    release = kit / "releases" / lane["code_sha256"]
    sys.path[:0] = [str(release), str(release / "src")]
    from maxrl.lag_ops_worker import code_hash
    if code_hash(release) != lane["code_sha256"]:
        raise ValueError("The kit's frozen Modal release changed")
    os.environ["MODAL_PROFILE"] = lane["profile"]
    import modal

    volume = modal.Volume.from_name(VOLUME, create_if_missing=False)
    volume.hydrate()
    calibration = volume_json(volume, "jobs/sort-calibrate/calibration.json")
    if calibration["length"] != 3:
        raise ValueError("The selected validation task does not have three labels")
    panel_sha = calibration["split_sha256"]["validation"]
    worker_sha = hashlib.sha256((HERE / "worker.py").read_bytes()).hexdigest()
    summary = {(seed, arm):None for seed in range(201, 206) for arm in ARMS}
    todo = []
    for seed, arm in summary:
        job = f"sort-{seed}-{arm}"
        manifest = read(kit / "workspace/manifests" / (job + ".json"))
        inventory = final_binding(volume, job, manifest)
        if inventory is None:
            if (out / (job + ".json")).exists():
                raise ValueError(f"Previously scored checkpoint disappeared: {job}")
            continue
        scope = dict(job=job, seed=seed, arm=arm, inventory_sha=inventory, manifest_key=digest_json(manifest),
                     volume=volume.object_id, profile=lane["profile"], release=lane["code_sha256"],
                     worker_sha=worker_sha, panel_sha=panel_sha)
        receipt = out / (job + ".json")
        if receipt.is_file():
            stored = read(receipt)
            if stored["binding"] != scope or digest_json(stored["result"]) != stored["result_sha256"]:
                raise ValueError(f"Changed binding or damaged result for {job}")
            summary[seed, arm] = check_result(stored["result"], scope)
            continue
        todo.append((scope, manifest))
    save_table(out, summary)
    print(f"{len(todo)} final checkpoints ready to score, {len(summary) - len(todo) - sum(v is not None for v in summary.values())} pending", flush=True)
    if check_only or not todo:
        return
    from scripts.modal_countdown import image

    app = modal.App("sorting-validation-permutations")
    score = app.function(image=image.add_local_file(HERE / "worker.py", "/opt/sorting-rescore/worker.py"),
                         gpu="A10", max_containers=1, retries=0, timeout=1200, scaledown_window=2,
                         volumes={"/countdown":volume.with_mount_options(read_only=True)},
                         serialized=True, include_source=False)(run_worker)
    with app.run(detach=True):
        for scope, manifest in todo:
            job = scope["job"]
            call_file = out / (job + ".call.json")
            if call_file.exists():
                saved = read(call_file)
                if saved["binding"] != scope:
                    raise ValueError(f"Outstanding call belongs to a different checkpoint: {job}")
                call = modal.FunctionCall.from_id(saved["call_id"])
            else:
                call = score.spawn(dict(job=job, manifest=manifest, inventory_sha=scope["inventory_sha"]))
                atomic(call_file, json.dumps(dict(binding=scope, call_id=call.object_id)).encode())
            try:
                result = call.get()
            except Exception:
                # An interrupted client must reattach to this call. Only a
                # provider-confirmed terminal failure permits a new launch.
                if any(node.function_call_id == call.object_id
                       and node.status.name in {"FAILURE", "INIT_FAILURE", "TERMINATED", "TIMEOUT"}
                       for node in call.get_call_graph()):
                    call_file.unlink(missing_ok=True)
                raise
            mean = check_result(result, scope)
            atomic(out / (job + ".json"), json.dumps(dict(binding=scope, result=result, result_sha256=digest_json(result)),
                                                     allow_nan=False, sort_keys=True).encode())
            summary[scope["seed"], scope["arm"]] = mean
            save_table(out, summary)
            call_file.unlink(missing_ok=True)
            print(f"{job}: {mean:.8f} across 768 assignments", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Read checkpoint availability without requesting a GPU")
    args = parser.parse_args()
    kit = Path.cwd()
    output = kit / "workspace/permutation-validation"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(kit, output, check_only=args.check_only)
    print(output / "permutation-means.csv")


if __name__ == "__main__":
    main()
