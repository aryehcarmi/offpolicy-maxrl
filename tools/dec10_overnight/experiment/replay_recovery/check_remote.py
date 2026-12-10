"""Verify every archived batch plus the original seed-101 parity result, without a GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import modal

CODE = Path(__file__).resolve().parent.parent
root=CODE.parent
def sha(vol,key):
    h=hashlib.sha256()
    for part in vol.read_file(key): h.update(part)
    return h.hexdigest()
def read(vol,key):
    return json.loads(b"".join(vol.read_file(key)))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("account",choices=["acarmi","aryehcarmi"]);a=p.parse_args().account
    assert modal.Workspace.from_context().hydrate().name==a
    native=modal.Volume.from_name("countdown-maxrl",environment_name="main")
    staged=modal.Volume.from_name("dec10-overnight-exploratory-v1",environment_name="main")
    records={}
    for seed in ((101,102,105) if a=="acarmi" else (103,104)):
        path=CODE/f"replay/reference/{seed}"
        reference=json.loads((path/"reference.json").read_bytes())
        source=json.loads((path/"run.json").read_bytes())
        base="/".join((["inputs"] if seed==105 else [])+["lag-window-v1/banks",str(seed),"candidates"])
        vol=staged if seed==105 else native
        descriptors={e.path.strip("/"):e.size for e in vol.listdir(base,recursive=True)}
        def probe(n):
            key=f"{base}/step-{96+n:06}"
            required=reference["steps"][str(n)]["rows_sha256"]
            if any(descriptors.get(key+"/"+k,0)<=0 for k in ("bank.json","rows.jsonl")):
                raise ValueError(key)
            if n in (1,32):
                obj=read(vol,key+"/bank.json")
                if (obj["rows_sha256"],obj["seed"],obj["global_step"],obj["checkpoint_id"]) != (
                      required,seed,96+n,source["run_id"]+"/step-000064") or sha(vol,key+"/rows.jsonl")!=required:
                    raise ValueError(key)
                return {"local_step":n,"global_step":96+n,"rows_sha256":required,"requested_length":reference["steps"][str(n)]["requested"]}
        with ThreadPoolExecutor(max_workers=3) as tp:
            checked=list(tp.map(probe,range(1,33)))
        records[seed]={"root":base,"file_pairs_listed":32,"independent_remote_byte_checks":[x for x in checked if x]}
    if a=="acarmi":
        pre=read(staged,"runs/5-countdown-101-A-Count-1e-6-0-parity-a1/result.json")
        assert pre["status"]=="complete" and all(abs(x["observed"]-x["expected"])<=1e-6*x["expected"] for x in pre["parity_checks"].values())
        records["original_parity"]=pre["parity_checks"]
    out=root/"collected"/a/"recovery-a-banks.json"
    out.write_text(json.dumps({"workspace":a,"verified_at":datetime.now(timezone.utc).isoformat(),"inputs":records},indent=2)+"\n")
    print(a,sorted(k for k in records if isinstance(k,int)), "verified")
