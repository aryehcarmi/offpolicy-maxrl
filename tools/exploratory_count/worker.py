"""Run one original seed-17 Count tuning trajectory with read-only SGD diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE = "8f790ec207578a13dffa0eaa422cdafffe02d090"
APP = "countdown-count-exploratory-tuning-v1"
RATES = {"count-seed17-lr-1.5e-6": 1.5e-6, "count-seed17-lr-2e-6": 2e-6}
PRICE = 1.2126
CHECKSUMS = {
    "configs/tune.json": "4d95840d632789b60a35f8533c0309cfe5e636ab4cc5408f0eededebf01c84e7",
    "data/manifest.json": "abdb27fbeeefdae2c9f6cce441811af401e07937f9b6bd4693f8a5cabb556186",
    "data/train.jsonl": "7236d3672f45a26713fde541aa980a0195b298e6ec4663a949ef5c9528b5354e",
    "data/validation.jsonl": "ac9c52af0b9176503344c24498d77ee46e0bab5d0203ffbe6e4db92e266ab985",
}


def validate_inputs(repo):
    for name, expected in CHECKSUMS.items():
        with (repo / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Input differs from the original tuning matrix: {name}")
    panels = json.loads((repo / "data/manifest.json").read_bytes())["panels"]
    for name in ("train", "validation"):
        entry = panels[name]
        if entry["sha256"] != CHECKSUMS["data/" + entry["file"]]:
            raise ValueError(f"Wrong split binding: {name}")


def validate_output(out):
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    expected = {"train": list(range(1, 97)), "validation": list(range(0, 97, 16))}
    if {m["split"] for m in metrics} != set(expected):
        raise ValueError("Unexpected metric split in exploratory run")
    for split, steps in expected.items():
        if [m["step"] for m in metrics if m["split"] == split] != steps:
            raise ValueError(f"Incomplete {split} metrics")
    diagnostics = [json.loads(line) for line in (out / "step-length.jsonl").read_text().splitlines()]
    if [record["step"] for record in diagnostics] != expected["train"]:
        raise ValueError("Incomplete per-update diagnostics")


def run(repo, job, out):
    from maxrl.config import Runtime, load_config
    from maxrl.train import train
    from tools.exploratory_count.diagnostics import instrument

    validate_inputs(repo)
    config = load_config(repo / "configs/tune.json", lr=RATES[job])
    runtime = Runtime(device="cuda", dtype="float32", generation_batch=8, score_batch=1, hourly_usd=PRICE)
    with instrument(out):
        train(config, runtime, repo / "data/manifest.json", out)
    validate_output(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=RATES)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(Path("/opt/offpolicy-maxrl"), args.job, args.out)
