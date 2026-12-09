"""Audit saved R2 peak and following candidate batches, using validation records only."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
from maxrl.verifier import verify


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    return json.loads(path.read_bytes())


def load_batch(seed, record, tokenizer):
    idx = record["batch_step"]
    path = ROOT / f"exports/banks/{seed}/candidates/step-{idx:06}"
    header = read(path / "bank.json")
    raw = (path / "rows.jsonl").read_bytes()
    assert header["rows_sha256"] == hashlib.sha256(raw).hexdigest() == record["candidate_sha256"]
    assert (header["seed"], header["global_step"], header["puzzle_ids"]) == (seed, idx, record["puzzle_ids"])
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == len({r["sample_id"] for r in rows}) == 256
    assert Counter(r["puzzle_id"] for r in rows) == dict.fromkeys(header["puzzle_ids"], 8)
    for r in rows:
        numbers, target = r["puzzle_id"].split("=")
        text = tokenizer.decode(r["response_ids"][:sum(r["response_mask"])], skip_special_tokens=True)
        assert r["reward"] == int(verify(text, list(map(int, numbers.split("-"))), int(target)))
    return {r["sample_id"]: r for r in rows}


def main():
    uses, pairs, quantiles, val_rows = [], [], [], []
    for seed in range(101, 106):
        job = ROOT / f"jobs/cd-{seed}-R2"
        tokenizer = Tokenizer.from_file(str(ROOT / f"exports/jobs/cd-{seed}-Fork/parent/checkpoint/tokenizer.json"))
        steps = {i: read(job / f"steps/{i:06}/metrics.json") for i in range(1, 65)}
        peak = max(steps.values(), key=lambda r: r["requested_displacement"])
        assert sum(r["requested_displacement"] == peak["requested_displacement"] for r in steps.values()) == 1
        first = peak["step"] if peak["step"] % 2 else peak["step"] - 1
        for batch, update in (("peak", first), ("next", first + 2)):
            if update > 64:
                continue
            one, two = steps[update], steps[update+1]
            rows1 = load_batch(seed, one, tokenizer)
            rows2 = load_batch(seed, two, tokenizer)
            assert rows1 == rows2 and one["candidate_sha256"] == two["candidate_sha256"]
            successes = Counter(r["puzzle_id"] for r in rows1.values() if r["reward"])
            for rec in (one, two):
                assert math.isclose(rec["one_success_frequency"], sum(k == 1 for k in successes.values()) / 32)
                assert math.isclose(rec["zero_success_frequency"], (32-len(successes)) / 32)
                summary = rec["successful_weights"]
                uses.append(dict(seed=seed, batch=batch, batch_step=rec["batch_step"], use=rec["step"]-update+1,
                                 local_update=rec["step"], success_count=sum(successes.values()),
                                 success_ess=rec["success_weight_ess"], requested_length=rec["requested_displacement"],
                                 realized_length=rec["realized_displacement"], success_weight_max=summary["max"]["weight"],
                                 success_weight_median=summary["p50"]["weight"], success_log_weight_max=summary["max"]["log_weight"]))
                for pop in ("successful_weights", "all_weights"):
                    for q, values in rec[pop].items():
                        quantiles.append(dict(seed=seed, batch=batch, local_update=rec["step"], population=pop, quantile=q, **values))
            low = two["successful_weights"]["min"]["log_weight"] - one["successful_weights"]["max"]["log_weight"]
            high = two["successful_weights"]["max"]["log_weight"] - one["successful_weights"]["min"]["log_weight"]
            unchanged = one["realized_displacement"] == 0
            if unchanged:
                assert one["all_weights"] == two["all_weights"]
                low = high = 0.0
            for rid, row in rows1.items():
                if not row["reward"]:
                    continue
                k = successes[row["puzzle_id"]]
                pairs.append(dict(seed=seed, batch=batch, batch_step=one["batch_step"], update_first=update,
                                  update_second=update+1, puzzle_id=row["puzzle_id"], response_id=rid, K=k,
                                  delta_log_weight=0 if unchanged else "", delta_lower_bound=low, delta_upper_bound=high,
                                  share_first=1 if k==1 else "", share_second=1 if k==1 else ""))
        for i in range(0,65,8):
            fn = job / f"validation/{i:06}.json"
            rec = read(fn) if fn.exists() else {}
            if rec:
                assert rec["step"] == i and len(rec["rows"]) == 128
                assert rec["pass1"] == sum(r["pass1"] for r in rec["rows"])/128
                assert rec["pass8"] == sum(r["pass8"] for r in rec["rows"])/128
            val_rows.append(dict(seed=seed,update=i,pass1=rec.get("pass1"),pass8=rec.get("pass8"),
                                 recorded=bool(rec),terminal_receipt=(job/"complete.json").is_file()))
    write_csv("batch-uses.csv",uses)
    write_csv("response-join.csv",pairs)
    write_csv("weight-distributions.csv",quantiles)
    write_csv("validation.csv",val_rows)
    for peak,nxt in zip(uses[1::4],uses[2::4]):
        print(peak["seed"],peak["local_update"],peak["success_ess"],peak["requested_length"],peak["realized_length"],
              nxt["success_count"],nxt["success_weight_max"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="Saved experiment workspace containing the jobs and training exports.")
    parser.add_argument("--output", type=Path, default=REPO / "results/lag-window/analysis/countdown/A2")
    args = parser.parse_args()
    ROOT, OUT = args.workspace.resolve(), args.output
    OUT.mkdir(parents=True, exist_ok=True)
    main()
