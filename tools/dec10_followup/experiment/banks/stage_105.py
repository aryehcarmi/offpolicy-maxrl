"""Stage missing fork and replay inputs in the exploratory volume, with no overwrites."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import modal


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def collect(root):
    inputs = {}
    prefix = Path("inputs/lag-window-v1")
    src = read(Path(__file__).with_name("source-fingerprints.json"))["105"]
    hashes = src["parent_hashes"]
    job = "jobs/cd-105-Fork"
    parent = root / "exports" / job / "parent"
    if {x.name for x in (parent / "checkpoint").iterdir()} != set(hashes):
        raise ValueError("Unexpected fork contents")
    for name, wanted in hashes.items():
        inputs[parent / "checkpoint" / name] = (prefix / job / "parent/checkpoint" / name, wanted)
    inputs[parent / "checkpoint-sha256.json"] = (prefix / job / "parent/checkpoint-sha256.json",
                                                sha(parent / "checkpoint-sha256.json"))
    baseline = root / "exports" / job / "validation/000000.json"
    if read(baseline)["checkpoint_id"] != src["parent_id"]:
        raise ValueError("Fork and its validation refer to different checkpoints")
    inputs[baseline] = (prefix / job / "validation/000000.json", sha(baseline))
    run = Path(src["r1_manifest"]["inputs"]["source_run"]).relative_to("/countdown/lag-window-v1")
    inventory = read(root / "inventory/sources.json")["105"]
    inputs[root / run] = (prefix / run, inventory["files"]["output/run.json"])
    for local in range(1, 33):
        g = local + 96
        rel = Path(f"banks/105/candidates/step-{g:06}")
        path = root / "exports" / rel
        bank = read(path / "bank.json")
        rec = read(root / f"jobs/cd-105-C/steps/{local:06}/metrics.json")
        if bank["global_step"] != g or bank["rows_sha256"] != rec["candidate_sha256"]:
            raise ValueError(f"Archived bank conflicts with Count metrics at {g}")
        inputs[path / "bank.json"] = (prefix / rel / "bank.json", sha(path / "bank.json"))
        inputs[path / "rows.jsonl"] = (prefix / rel / "rows.jsonl", bank["rows_sha256"])
    return inputs


def main(root):
    if os.environ.get("MODAL_PROFILE") != "acarmi":
        raise ValueError("Stage only into the approved acarmi workspace")
    inputs = collect(root)
    records = {}
    for path, (key, expected) in inputs.items():
        if sha(path) != expected:
            raise ValueError(f"Source SHA-256 mismatch: {key}")
        records[key.as_posix()] = dict(sha256=expected, size=path.stat().st_size)
    volume = modal.Volume.from_name("dec10-overnight-exploratory-v1", environment_name="main",
                                    create_if_missing=True)
    receipt = dict(cohort="added Dec 10, exploratory", seed=105, files=records)
    receipt_raw = (json.dumps(receipt, sort_keys=True) + "\n").encode()
    receipt_path = "inputs/seed-105-transfer.json"
    try:
        previous = b"".join(volume.read_file(receipt_path))
    except (FileNotFoundError, modal.exception.NotFoundError):
        previous = None
    if previous is not None and previous != receipt_raw:
        raise ValueError("Existing transfer receipt differs; refusing to overwrite")
    if previous is None:
        with volume.batch_upload(force=False) as transfer:
            for path, (key, _) in inputs.items():
                transfer.put_file(path, key.as_posix())
            transfer.put_file(io.BytesIO(receipt_raw), receipt_path)
    returned = b"".join(volume.read_file(receipt_path))
    if returned != receipt_raw:
        raise ValueError("Transfer receipt not readable intact")
    sizes = {i.path.lstrip("/"): i.size for i in volume.listdir("inputs", recursive=True)}
    if any(sizes.get(key) != item["size"] for key, item in records.items()):
        raise ValueError("Missing or truncated uploaded input")
    print(f"{len(records)} source-verified files staged, {sum(v['size'] for v in records.values())} bytes. "
          "GPU workers independently verify the checkpoint and per-batch hashes before use.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    main(parser.parse_args().artifacts)
