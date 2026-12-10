"""Publish the isolated sorting queue and retrieve only its validation checkpoints."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from maxrl.lag_engine import RunManifest
from maxrl.lag_ops_worker import validate_request
from maxrl.lag_sort import LABELS, make_splits
from scripts.lag_ops_relay import write_once, canonical
from scripts.lag_portable_store import Store
from tools.sorting_fresh.control import (LOCAL_QUEUE, OUTPUTS, QUEUE, SEEDS, STEPS, digest, job_id,
                                        manifest_for, queue_for, read)


def hub_store(workspace):
    cfg = read(workspace / "controller/config.json")["lanes"]["m3"]
    if cfg["provider"] != "exchange":
        raise ValueError("Expected the private sorting exchange")
    return Store(cfg["exchange"])


def validate_local(workspace, queue):
    if [r["job"] for r in queue["requests"]] != [job_id(s) for s in SEEDS]:
        raise ValueError("Unexpected extra sorting jobs")
    for seed, r in zip(SEEDS, queue["requests"], strict=True):
        source = read(workspace / f"manifests/sort-{seed}-Fresh.json")
        validate_request(r)
        if (r["manifest"] != manifest_for(source, seed) or RunManifest(**r["manifest"]).end != 64):
            raise ValueError("Exploratory Fresh differs from the existing arm")


def publish(workspace):
    store = hub_store(workspace)
    primary = store.read_json("control/plan.json")
    reg = store.read_json("control/registration.json")
    queue = queue_for(primary, reg)
    validate_local(workspace, queue)
    local = workspace / LOCAL_QUEUE
    if local.exists() and read(local) != queue:
        raise ValueError("Previously published local queue differs")
    store.write_json(QUEUE, queue, immutable=True)
    if store.read_json(QUEUE) != queue or store.read_json("control/plan.json") != primary:
        raise RuntimeError("Queue readback failed")
    write_once(local, canonical(queue))
    return queue


def sync(workspace):
    from scripts.lag_sort_readout import validate_snapshot

    queue = read(workspace / LOCAL_QUEUE)
    validate_local(workspace, queue)
    store = hub_store(workspace)
    available = set(store.list_keys(OUTPUTS + "/"))
    if not available:
        return 0
    labels = {p.puzzle_id: LABELS[p.numbers.index(sorted(p.numbers)[1])] for p in make_splits(3)["validation"]}
    received = 0
    for req in queue["requests"]:
        job = req["job"]
        manifest = RunManifest(**req["manifest"])
        for step in STEPS:
            key = f"{job}/validation/{step:06}.json"
            remote = OUTPUTS + "/" + key
            target = workspace / "jobs" / key
            if remote not in available or target.exists():
                continue
            with TemporaryDirectory(dir=workspace) as temp:
                path = Path(temp) / "validation.json"
                store.get_file(remote, path)
                doc = read(path)
                validate_snapshot(doc, manifest, step, labels)
                if doc["responses"] != step * 256:
                    raise ValueError("Wrong response counter for sorting Fresh")
                write_once(target, path.read_bytes())
            received += 1
    return received


def refresh(workspace, state):
    """Use the existing analysis wakeups. Redraw only when validation coverage changes."""
    path = workspace / LOCAL_QUEUE
    if not path.exists():
        return True
    paths = [workspace / f"jobs/{job_id(s)}/validation/{step:06}.json" for s in SEEDS for step in STEPS]
    tracking = state.setdefault("sorting_fresh", {})
    now = datetime.now(timezone.utc)
    previous = tracking.get("checked_at")
    if not all(p.exists() for p in paths) and (
            not previous or (now - datetime.fromisoformat(previous)).total_seconds() >= 600):
        tracking["checked_at"] = now.isoformat()
        sync(workspace)
    present = [str(p.relative_to(workspace)) for p in paths if p.is_file()]
    if tracking.get("plotted") != present:
        from scripts import lag_sort_readout, lag_validation_figures

        lag_sort_readout.build(workspace)
        lag_validation_figures.build(workspace)
        tracking["plotted"] = present
    return len(present) == len(paths)


def bundle(workspace):
    source = Path(__file__).resolve().parents[1] / "tools/sorting_fresh"
    target = workspace / "handoff/Sorting-Fresh-control.zip"
    with TemporaryDirectory(dir=target.parent) as temp:
        archive = Path(temp) / target.name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as out:
            for name in ("run.py", "control.py"):
                out.write(source / name, "sorting-fresh/" + name)
        with ZipFile(archive) as out:
            if out.testzip() or any(out.read("sorting-fresh/" + n) != (source/n).read_bytes()
                                   for n in ("run.py", "control.py")):
                raise ValueError("Sorting companion package failed validation")
        archive.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["publish", "sync", "bundle"])
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve(strict=True)
    if args.action == "publish":
        print("Verified queue", digest(publish(root)))
    elif args.action == "sync":
        print("New validation exports", sync(root))
    else:
        print(bundle(root))
