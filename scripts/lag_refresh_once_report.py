"""Reproduce Refresh-once diagnostics from released endpoints and optional saved training steps."""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEEDS = range(101, 106)


def key(value):
    data = json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(raw)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def csv_file(name, rows, output=None):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
    write((output or OUT) / name, buf.getvalue().encode())


def step_lengths(workspace, output):
    steps=[]
    for s in SEEDS:
        for i in range(1,33):
            rec={"seed":s,"local_update":i}
            for arm,label in (("C","C"),("Refresh-once","R1")):
                job=f"cd-{s}-{arm}"
                base=workspace if arm=="C" else workspace/"analysis/tuesday-wednesday/R1/collected"
                p=base/f"jobs/{job}/steps/{i:06}/metrics.json"
                m=read(p)
                manifest=read(workspace/f"manifests/{job}.json")
                if (m["manifest_key"],m["step"],m["batch_step"])!=(key(manifest),i,96+i):
                    raise ValueError(f"Invalid {job} step {i}")
                for typ in ("requested","realized"):
                    val=m[typ+"_displacement"]
                    if not isinstance(val,(int,float)) or not math.isfinite(val) or val<0:
                        raise ValueError(f"Invalid {typ} step length for {job} at update {i}")
                    rec[f"{label}_{typ}_length"]=val
            steps.append(rec)
    csv_file("step-lengths.csv",steps,output)


def report(release):
    indices = {}
    for split in ("validation", "test"):
        with (release / f"{split}-endpoints.csv").open(newline="") as stream:
            indices[split] = {r["job"]: (r["checkpoint_id"], r["sha256"]) for r in csv.DictReader(stream)}
    for split, endpoint, panel_count, samples in (("validation","validation/000032.json",128,1024),("test","test.json",256,4096)):
        per_seed=[]
        for s in SEEDS:
            result={"seed":s,"R1_status":"complete","C_pass1":None,"R1_pass1":None,"R1_minus_C_pp":None}
            ids=None
            for arm,label in (("C","C"),("Refresh-once","R1")):
                job=f"cd-{s}-{arm}"
                path=release/"countdown"/job/endpoint
                v=read(path)
                checkpoint, digest = indices[split][job]
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Release index disagrees with {job} on {split}")
                puzzle_ids=[r["puzzle_id"] for r in v["rows"]]
                expected=(32,8192,samples,checkpoint)
                if (v["step"],v["responses"],v["evaluation_responses"],v["checkpoint_id"])!=expected:
                    raise ValueError(f"Endpoint identity/budget mismatch for {job}")
                if len(puzzle_ids)!=panel_count or len(set(puzzle_ids))!=panel_count or ids is not None and puzzle_ids!=ids:
                    raise ValueError(f"Unpaired panel for {job}")
                ids=puzzle_ids
                if v["pass1"]!=statistics.mean(r["pass1"] for r in v["rows"]):
                    raise ValueError(f"Incorrect pass@1 aggregate for {job}")
                result[label+"_pass1"]=v["pass1"]
            result["R1_minus_C_pp"]=100*(result["R1_pass1"]-result["C_pass1"])
            per_seed.append(result)
        csv_file(split + "-paired.csv", per_seed)
        diffs = [row["R1_minus_C_pp"] for row in per_seed]
        avg = statistics.mean(diffs)
        margin = 2.7764451051977987 * statistics.stdev(diffs) / math.sqrt(len(diffs))
        csv_file(split + "-summary.csv", [dict(endpoint=split, available_pairs=len(diffs),
                 mean_difference_pp=avg, lower95_pp=avg-margin, upper95_pp=avg+margin)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=REPO / "results/lag-window")
    parser.add_argument("--workspace", type=Path, help="Optionally recompute step lengths from saved training metrics.")
    parser.add_argument("--output", type=Path, default=REPO / "results/lag-window/analysis/countdown/refresh-once")
    parser.add_argument("--step-output", type=Path, help="Directory for step-lengths.csv; defaults to the recorded Refresh-once comparison directory.")
    args = parser.parse_args()
    OUT = args.output
    OUT.mkdir(parents=True, exist_ok=True)
    report(args.release)
    if args.workspace:
        step_lengths(args.workspace, args.step_output or (args.release / "refresh-once"))
