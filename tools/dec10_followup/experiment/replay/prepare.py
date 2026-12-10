"""Pin the fork inputs, archived batch digests, reference step lengths and a new test panel."""
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE.parents[3]
REPO = ART.parent / "offpolicy-maxrl"
REF = HERE / "reference"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def main():
    REF.mkdir(exist_ok=True)
    for seed in range(101, 106):
        sub = REF / str(seed)
        sub.mkdir(exist_ok=True)
        job = ART / "jobs" / f"cd-{seed}-C"
        manifest = read(job / "manifest.json")
        src = ART / "source" / str(seed) / Path(manifest["inputs"]["source_run"]).parent.parent.name / "output/run.json"
        shutil.copyfile(src, sub / "run.json")
        shutil.copyfile(job / "manifest.json", sub / "manifest.json")
        fork = ART / "exports" / "jobs" / f"cd-{seed}-Fork" / "parent"
        archived = ART / "analysis/dec-08-validation-results-and-batches/banks" / str(seed) / "candidates"
        validation = ART / "jobs" / f"cd-{seed}-Fork" / "validation/000000.json"
        shutil.copyfile(validation, sub / "baseline.json")
        base = read(validation)
        assert base["checkpoint_id"] == read(fork / "checkpoint/maxrl_checkpoint.json")["checkpoint_id"]
        info = {"parent_hashes": read(fork / "checkpoint-sha256.json"), "parent_id": base["checkpoint_id"],
                "source_sha256": sha(src), "panel_sha256": sha(ART / "panels/countdown-final.json"),
                "baselines": {}, "steps": {}}
        for arm in ("C", "F32"):
            c = ART / "jobs" / f"cd-{seed}-{arm}" / "complete.json"
            info["baselines"][arm] = read(c)
        for n in range(1, 33):
            m = read(job / f"steps/{n:06}/metrics.json")
            batch = archived / f"step-{96+n:06}"
            actual = sha(batch / "rows.jsonl")
            assert actual == m["candidate_sha256"] == read(batch / "bank.json")["rows_sha256"]
            info["steps"][n] = {"requested": m["requested_displacement"], "rows_sha256": actual}
        write(sub / "reference.json", info)

    data = REPO / "data"
    metadata = read(data / "manifest.json")
    previously_seen = set()
    for panel in ("discovery", "confirmation", "validation", "test", "train"):
        source = data / metadata["panels"][panel]["file"]
        assert sha(source) == metadata["panels"][panel]["sha256"]
        with source.open() as stream:
            previously_seen.update(json.loads(line)["puzzle_id"] for line in stream)
    frozen = read(ART / "panels/countdown-final.json")
    previously_seen.update(p["puzzle_id"] for p in frozen["puzzles"])
    for extra in ("course-example.jsonl", "li-replication-heldout.jsonl"):
        source = ART / "panels" / extra
        assert sha(source) == frozen["exclusions"][extra]["sha256"]
        previously_seen.update(json.loads(line)["puzzle_id"] for line in source.read_text().splitlines())
    pop = data / metadata["panels"]["test_population"]["file"]
    assert sha(pop) == metadata["panels"]["test_population"]["sha256"]
    candidates = [p for line in pop.read_text().splitlines() if (p := json.loads(line))["puzzle_id"] not in previously_seen]
    salt = "dec10-overnight/countdown/fresh-panel/v1"
    candidates.sort(key=lambda p: hashlib.sha256((salt + "|" + p["puzzle_id"]).encode()).digest())
    quota = Counter(len(p["numbers"]) for p in frozen["puzzles"])
    rows = [p for n in sorted(quota) for p in [p for p in candidates if len(p["numbers"]) == n][:quota[n]]]
    assert len({p["puzzle_id"] for p in rows}) == 256 and Counter(map(lambda p: len(p["numbers"]), rows)) == quota
    shutil.copyfile(ART / "panels/countdown-final.json", REF / "original-test.json")
    write(REF / "untouched-panel.json", {"label": "added Dec 10, exploratory", "salt": salt,
          "split_sha256": sha(data / "manifest.json"), "population_sha256": sha(pop), "puzzles": rows,
          "excluded_panels": ["train", "validation", "test", "discovery", "confirmation", "countdown-final",
                              "course-example", "li-replication-heldout"]})
    print("Verified all five fork IDs and all 160 archived batch hashes; selected 256 disjoint test puzzles.")


if __name__ == "__main__":
    main()
