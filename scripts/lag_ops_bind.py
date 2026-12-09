"""Freeze the path, dataset and parent bindings for all prespecified workers."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

from maxrl.lag_data import freeze_json
from maxrl.lag_engine import MATCHED, RunManifest
from maxrl.lag_ops import graph
from maxrl.lag_ops_worker import payload_hash, write_json


def manifests(workspace, base_commit):
    sources = json.loads((workspace / "inventory/sources.json").read_bytes())
    volume = Path("/countdown")
    study = volume / "lag-window-v1"
    jobs = study / "jobs"
    latest = {j.id: j for j in graph("upgrade")}
    bindings = {"smoke": {}}
    for key, job in latest.items():
        if job.arm == "smoke":
            continue
        seed = str(job.seed)
        dependencies = []
        if job.task == "countdown":
            source = sources[seed]
            attempt = source["attempt"]
            source_path = volume / attempt if job.lane == "m2" else study / "source" / seed / attempt
            prefix = "cd-" + seed + "-"
            inputs = dict(
                split_manifest=volume / "data/manifest.json",
                source_run=source_path / "output/run.json",
                sampler64=source_path / "output/checkpoints/step-000064",
                bank_root=study / "banks",
                final_panel=study / "panels/countdown-final.json",
            )
            if job.arm == "Fork" and 96 in source["retained_steps"]:
                inputs["retained96"] = source_path / "output/checkpoints/step-000096"
            if job.arm not in ("Fork", "Old-probes"):
                fork = jobs / (prefix + "Fork")
                inputs.update(
                    parent=fork / "parent/checkpoint", parent_validation=fork / "validation/000000.json"
                )
            if job.arm == "F160":
                inputs["continuation"] = jobs / (prefix + "F32")
            if job.arm in MATCHED:
                inputs["count_run"] = jobs / (prefix + "C")
            if job.lane != latest[prefix + "Fork"].lane or job.lane.startswith("a"):
                dependencies.append(str(workspace / "controller/ready" / job.lane / (key + ".json")))
        else:
            inputs = (
                {}
                if job.arm == "Calibrate"
                else dict(calibration=jobs / "sort-calibrate/calibration.json", tuning=jobs)
            )
            if job.arm in MATCHED:
                inputs["count_run"] = jobs / ("sort-" + seed + "-C")
        manifest = asdict(
            RunManifest(
                job.task,
                job.arm,
                job.seed,
                base_commit,
                {k: str(v) for k, v in inputs.items()},
                lr=job.lr,
            )
        )
        path = workspace / "manifests" / (key + ".json")
        freeze_json(path, manifest)
        bindings[key] = dict(
            path=str(path), sha256=payload_hash(manifest), requires_transfer=dependencies
        )
    return bindings


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--base-commit", required=True)
    args = parser.parse_args()
    root = args.workspace.resolve()
    bindings = manifests(root, args.base_commit)
    write_json(root / "inventory/bindings.json", bindings)
    print(f"Frozen {len(bindings) - 1} experiment manifests")


if __name__ == "__main__":
    main()
