"""Freeze source fingerprints and original R1 prompt schedules for the exploratory bank."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def build(root):
    comparison = read(root / "analysis/tuesday-wednesday/R1-comparison.json")
    sources = read(root / "inventory/sources.json")
    records = {}
    for seed in range(101, 106):
        job = f"cd-{seed}-Refresh-once"
        manifest = root / f"manifests/{job}.json"
        assert sha(manifest) == comparison["manifest_file_sha256"][str(seed)]
        source_run = Path(read(manifest)["inputs"]["source_run"]).relative_to("/countdown/lag-window-v1")
        assert sha(root / source_run) == sources[str(seed)]["files"]["output/run.json"]
        old = root / "analysis/tuesday-wednesday/R1/collected/jobs" / job / "steps"
        parent = root / f"exports/jobs/cd-{seed}-Fork/parent"
        parent_id = read(parent / "checkpoint/maxrl_checkpoint.json")["checkpoint_id"]
        prompt_hashes = {}
        for local in range(1, 33):
            metrics = read(old / f"{local:06}/metrics.json")
            assert metrics["parent_id"] == parent_id and metrics["batch_step"] == local + 96
            prompt_hashes[local + 96] = ids_digest(metrics["puzzle_ids"])
        records[seed] = dict(
            r1_manifest=read(manifest), r1_manifest_sha256=sha(manifest), parent_id=parent_id,
            parent_hashes=read(parent / "checkpoint-sha256.json"),
            split_hash=sources[str(seed)]["split_sha256"], prompt_hashes=prompt_hashes,
        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    args = parser.parse_args()
    output = Path(__file__).with_name("source-fingerprints.json")
    data = json.dumps(build(args.artifacts), sort_keys=True, indent=2) + "\n"
    if output.is_file() and output.read_text() != data:
        raise ValueError("Refusing to replace different source fingerprints")
    if not output.exists():
        output.write_text(data)
