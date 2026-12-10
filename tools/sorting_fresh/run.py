"""Consume the three additional Fresh requests from an initialized sorting kit."""
import argparse
from datetime import datetime, timezone
import fcntl
import io
import json
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory

from control import (OUTPUTS, QUEUE, RATE_KEY, RATES, ROOT, STEPS, completed_parents, digest,
                     launch_capacity, queue_for, read)


def optional_json(volume, key):
    try:
        return json.loads(b"".join(volume.read_file("lag-window-v1/" + key)))
    except FileNotFoundError:
        return None


def check_endpoint(volume, name, key):
    end = optional_json(volume, f"jobs/{name}/complete.json")
    if end is None or (end["manifest_key"], end["step"], end["checkpoint_id"]) != (
            key, 64, f"lag-window-v1/{key}/step-000064"):
        raise ValueError(f"Missing or mismatched final checkpoint for {name}")


def ensure_rates(volume):
    path = "lag-window-v1/" + RATE_KEY
    if optional_json(volume, RATE_KEY) is None:
        try:
            with volume.batch_upload() as upload:
                upload.put_file(io.BytesIO(json.dumps(RATES, sort_keys=True).encode()), path)
        except FileExistsError:
            pass
    if optional_json(volume, RATE_KEY) != RATES:
        raise ValueError("Worker volume contains a different exploratory rate file")


def export_validation(volume, store, req, exported):
    job = req["job"]
    if optional_json(volume, f"jobs/{job}/manifest.json") != req["manifest"]:
        return
    for step in STEPS:
        key = f"{job}/validation/{step:06}.json"
        if key in exported:
            continue
        try:
            with TemporaryDirectory() as temp:
                path = Path(temp) / "validation.json"
                with path.open("wb") as dest:
                    volume.read_file_into_fileobj("lag-window-v1/jobs/" + key, dest)
                doc = read(path)
                if doc["step"] != step or (step and doc["checkpoint_id"] !=
                        f"lag-window-v1/{digest(req['manifest'])}/step-{step:06}"):
                    raise ValueError(f"Unexpected validation checkpoint in {key}")
                store.put_file(OUTPUTS + "/" + key, path, immutable=True)
        except FileNotFoundError:
            continue
        exported.add(key)


def consume(kit, work):
    from maxrl.lag_ops_worker import code_hash, validate_request, write_json
    from scripts.lag_portable_store import Store, AwsError

    ctl = kit / "workspace/controller"
    lane = read(ctl / "config.json")["lanes"]["m3"]
    release = kit / "releases" / read(kit / "kit.json")["releases"]["modal"]
    if (lane["provider"] != "modal" or not lane["profile"] or lane["code_sha256"] != release.name
            or code_hash(release) != release.name):
        raise ValueError("Expected the initialized sorting kit and its verified Modal release")
    store = Store(read(ctl / "portable.json")["stores"]["m3"])
    queue = store.read_json(QUEUE)
    release_plan = store.read_json("control/plan.json")
    reg = store.read_json("control/registration.json")
    account = read(ctl / "noon/m3.json")["account"]
    if (queue != queue_for(release_plan, reg) or queue["account_fingerprint"] != digest(["lag-window-v1", "modal", account])
            or release_plan["code_sha256"] != lane["code_sha256"]):
        raise ValueError("The extra requests do not match the registered lane or original Fresh runs")
    for req in queue["requests"]:
        validate_request(req)
        seed = req["manifest"]["seed"]
        if read(kit / f"workspace/manifests/sort-{seed}-Fresh.json") != release_plan["requests"][f"sort-{seed}-Fresh"]["manifest"]:
            raise ValueError(f"Local Fresh manifest differs for seed {seed}")
    os.environ["MODAL_PROFILE"] = lane["profile"]
    import modal
    from modal.config import config

    client = modal.Client.from_credentials(*(config.get(k, profile=lane["profile"], use_env=False)
                                             for k in ("token_id", "token_secret")))
    volume = modal.Volume.from_name("countdown-maxrl", client=client)
    worker = modal.Function.from_name("maxrl-lag-window-v1", "worker", client=client)
    claims = modal.Dict.from_name("maxrl-lag-window-v1-claims", client=client)
    statefile = work / "state.json"
    state = read(statefile) if statefile.exists() else {"queue_sha256": digest(queue), "handles": {}, "exports": []}
    if state["queue_sha256"] != digest(queue):
        raise ValueError("Local state belongs to another queue")
    handles = state["handles"]
    exports = set(state["exports"])
    checked = False
    previous = None
    while True:
        now = datetime.now(timezone.utc)
        try:
            status = store.read_json("control/lane-status.json")
            parents = completed_parents(queue, status)
            requests = queue["requests"]
            ready = len(parents) == len(queue["after_complete"])
            receipts = {}
            if ready:
                if not checked:
                    for name, identity in queue["after_complete"].items():
                        check_endpoint(volume, name, identity)
                    ensure_rates(volume)
                    checked = True
                for req in requests:
                    job = req["job"]
                    claim = claims.get((job, 1))
                    if claim:
                        if claim[0] != digest(req):
                            raise ValueError(f"Another request already claimed {job}")
                        handles[job] = claim[1]
                    if job in handles:
                        export_validation(volume, store, req, exports)
                        receipt = optional_json(volume, f"control/{job}/1/receipt.json")
                        if receipt:
                            if receipt["request_sha256"] != digest(req) or receipt["job"] != job:
                                raise ValueError(f"Invalid worker receipt for {job}")
                            receipts[job] = receipt
                        elif not claim:
                            # A provider-reported terminal failure before the worker claimed the input
                            # warrants attention. Replaying that input could allocate another GPU.
                            call = modal.FunctionCall.from_id(handles[job], client=client)
                            if any(n.function_call_id == handles[job] and n.status.name in
                                   {"FAILURE", "INIT_FAILURE", "TERMINATED", "TIMEOUT"} for n in call.get_call_graph()):
                                raise RuntimeError(f"Inspect Modal call {handles[job]} for {job}")
                reg = store.read_json("control/registration.json")
                if reg["account_fingerprint"] != queue["account_fingerprint"]:
                    raise ValueError("Sorting workspace registration changed")
                slots = launch_capacity(release_plan, reg, status, handles, receipts, requests, now)
                for req in [r for r in requests if r["job"] not in handles][:slots]:
                    call = worker.with_options(timeout=req["timeout_seconds"] + 120).spawn(req)
                    handles[req["job"]] = call.object_id
                    write_json(statefile, state)
            state["exports"] = sorted(exports)
            write_json(statefile, state)
            public = dict(queue_sha256=state["queue_sha256"], completed_dependencies=len(parents),
                          handles=handles.copy(), receipts=receipts, validation_files=len(exports))
            if public != previous:
                store.write_json(OUTPUTS + "/status.json", public, immutable=False)
                print(f"{len(parents)}/12 predecessors complete, {len(handles)}/3 submitted, "
                      f"{len(receipts)}/3 settled, {len(exports)}/15 validation exports", flush=True)
                previous = public
            if len(receipts) == len(requests):
                if any(r["status"] != "complete" for r in receipts.values()):
                    raise RuntimeError("A Fresh worker failed. See the worker receipts in the sorting exchange.")
                if len(exports) == len(STEPS) * len(requests):
                    return
            if all(now.timestamp() > datetime.fromisoformat(r["finish_by"]).timestamp() + 600 for r in requests):
                raise RuntimeError("The original sorting cutoff passed before all exports arrived")
        except (AwsError, ConnectionError, modal.exception.ConnectionError) as exc:
            print(f"Connection unavailable ({type(exc).__name__}). Checking again in five minutes.", flush=True)
            if now > datetime.fromisoformat(queue["requests"][0]["finish_by"]):
                raise
        time.sleep(300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    kit = Path.cwd()
    project = kit / "project"
    sys.path[:0] = [str(project), str(project / "src")]
    work = kit / "workspace" / ROOT
    work.mkdir(parents=True, exist_ok=True)
    with (work / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("The Fresh companion is already running.")
            return
        consume(kit, work)


if __name__ == "__main__":
    main()
