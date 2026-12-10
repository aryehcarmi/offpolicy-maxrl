"""Offline preflight on the exact archived batches and frozen validation RNG."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from worker import METHOD, REFERENCE, get_batch, make_worker, read, verify_parity
from maxrl.lag_runtime import check_hashes
from maxrl.rollout import stream_seed

HERE = Path(__file__).resolve().parent
ART = HERE.parents[3]
REPO = ART.parent / "offpolicy-maxrl"


def main():
    banks = ART / "analysis/dec-08-validation-results-and-batches/banks"
    with TemporaryDirectory(prefix="dec10-countdown-check-") as directory:
        root = Path(directory)
        (root / "data").symlink_to(REPO / "data")
        output = root / "scratch"
        output.mkdir()
        (output / "banks").mkdir()
        (output / "banks/A").symlink_to(banks)
        checks = {}
        panel = None
        for seed in range(101, 106):
            req = dict(id=f"check-{seed}", seed=seed, action="parity", candidate_set="A", rule="Count", rate=1e-6)
            w, info = make_worker(req, root, output, output)
            assert w.m.validation_steps.index(32) == 4
            # Capture the seed handed to the real generator without loading a policy.
            with patch("maxrl.lag_runtime.generate_groups") as generator:
                w.group(None, None, w.validation[:8], 8, "check-id", "validation", w.m.validation_steps.index(32))
                assert generator.call_args.kwargs["seed"] == stream_seed(seed, "lag-window-v1", "countdown", "validation", 4, "")
            fork = ART / "exports/jobs" / f"cd-{seed}-Fork/parent/checkpoint"
            check_hashes(fork, info["parent_hashes"])
            for step in range(1, 33):
                rows, sha = get_batch(w, output, info, "A", step)
                assert len(rows) == 32 and sum(map(len, rows)) == 256
            verified = dict(source="full fork files and 32 archived batches checked", expected_lengths={
                j: info["steps"][j]["requested"] for j in ("1", "32")})
            checks[str(seed)] = verified
            panel = {r.puzzle_id for r in w.test}
        fresh = read(REFERENCE / "untouched-panel.json")
        assert not {r["puzzle_id"] for r in fresh["puzzles"]} & panel
        fake = {"status":"complete","action":"parity","seed":101,"candidate_set":"A","rate":1e-6,"rule":"Count",
                "parity_checks":{k:{"expected":v,"observed":v} for k,v in checks["101"]["expected_lengths"].items()}}
        verify_parity(fake)
        fake["parity_checks"]["32"]["observed"] *= 1.01
        try:
            verify_parity(fake)
        except ValueError:
            pass
        else:
            raise RuntimeError("Bad step 32 should not pass parity")
    print(json.dumps({"label":"offline source and dispatch preflight", "read_files":checks,
                      "methods":METHOD, "original_test":len(panel), "fresh_test":len(fresh["puzzles"]),
                      "note":"The seed-101 SGD parity gate runs on the actual GPU."},indent=2))


if __name__ == "__main__":
    main()
