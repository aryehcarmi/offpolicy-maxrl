"""Verify eight-puzzle Countdown test batches before reusing an interrupted attempt."""
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from maxrl.rollout import stream_seed
from maxrl.schema import read_responses


# Digests of the reference files shipped in the original scorer's image.
PANEL = {
    "test": ("original-test.json", "db175098cd23e9260311d7f34d13e91aab35789ddba8e0c2608afc3340bab188"),
    "fresh-panel": ("untouched-panel.json", "1a6848f1d7e5f86bba8714e03de3cadcc67f55a6e1366642be8474caadc51722"),
}
MANIFEST = {
    101: "fa1056934dd6ea232bfbad3e5ecefe993306bcbc0e72724c40e9605c57088e3e",
    102: "e131ab2c331fa56e3a0cf8ab40e789d84b8b9891c9fde26edba0c8b4a2ae9ebc",
    103: "8d071bba9107942aec95f30424f1243e1b68f159388a1a1f35be04d606d7d6ce",
    104: "9072c4d831325239c24c215d96e6300bc04f164717724dfaca0e7037cf6c2ba4",
    105: "1e87867344cd98fdeba6bdf0564ca2ff84c23d9d120662820fdadce8f4797cac",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_batches(req, volume, reference):
    """Map starting puzzle offsets to (original file, SHA-256). Never write or expose scores."""
    old = req["retry_of"]
    if (not re.fullmatch(r"[a-zA-Z0-9._-]+-a1", old) or req["id"] != old[:-1] + "2"
            or req["task"] != "countdown" or req["step"] != 32 or req["action"] not in PANEL):
        raise ValueError("Invalid Countdown test retry binding")
    parent = Path(volume) / "runs" / old
    files = sorted((parent / "sealed/test-draws").glob("*.jsonl"))
    if not files:
        return {}
    # The retry may run in a different workspace or with a different timeout.
    started = json.loads((parent / "replay-started.json").read_bytes())
    submitted = json.loads((Path(volume) / "receipts" / old / "request.json").read_bytes())
    if started != submitted or started["id"] != old:
        raise ValueError("Original run and submission receipts disagree")
    logistics = {"id", "retry_of", "scoring_workspace", "seconds", "mirrored", "qualified_banks"}
    if {k: v for k, v in started.items() if k not in logistics} != {k: v for k, v in req.items() if k not in logistics}:
        raise ValueError("Retry configuration or checkpoint differs from the original")
    seed, identity = req["seed"], req["checkpoint_id"]
    name, panel_hash = PANEL[req["action"]]
    panel = Path(reference) / name
    if sha256(panel) != panel_hash or sha256(Path(reference) / str(seed) / "manifest.json") != MANIFEST[seed]:
        raise ValueError("Panel or training manifest differs from the original scorer")
    puzzles = [row["puzzle_id"] for row in json.loads(panel.read_bytes())["puzzles"]]
    pool = f"lag-window-v1/countdown/{seed}/test/0//{identity}"
    base_seed = stream_seed(seed, "lag-window-v1", "countdown", "test", 0, "")
    batches = {}
    for index, src in enumerate(files):
        offset = 8 * index
        if offset >= len(puzzles) or src.name != f"{offset:06}.jsonl":
            raise ValueError("Saved test batches must be a contiguous panel prefix")
        checksum = sha256(src)
        expected = ((puzzle, f"{pool}/{puzzle}/{stream_seed(base_seed, puzzle)}/{draw}")
                    for puzzle in puzzles[offset:offset + 8] for draw in range(16))
        for response, (puzzle, sample_id) in zip(read_responses(src), expected, strict=True):
            if (response.checkpoint_id, response.pool, response.puzzle_id, response.sample_id) != (identity, pool, puzzle, sample_id):
                raise ValueError(f"Wrong checkpoint, puzzle, or sample stream in {src.name}")
        batches[offset] = (src, checksum)
    return batches


def restore_before_evaluation(req, volume, reference):
    """Carry original batches into a new, single-writer retry before sampling starts."""
    batches = verified_batches(req, volume, reference)
    dest = Path(volume) / "runs" / req["id"] / "sealed/test-draws"
    restored = {}
    for src, checksum in batches.values():
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / src.name
        if target.exists():
            if sha256(target) != checksum:
                raise ValueError(f"Existing destination differs for {src.name}")
        else:
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                staged = Path(tmp) / src.name
                shutil.copyfile(src, staged)
                if sha256(staged) != checksum:
                    raise ValueError(f"Saved batch changed during restore: {src.name}")
                staged.rename(target)
        restored[src.name] = checksum
    return restored
