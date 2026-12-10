"""Generate exactly five missing short-lag batches for seed 104 on a private recovery volume."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import generate as bank
from maxrl.data import digest
from maxrl.lag_data import store_bank
from maxrl.lag_engine import RunManifest
from maxrl.lag_runtime import Worker, check_hashes, read
from maxrl.model import checkpoint_id

def main():
    spec=read(Path(__file__).with_name("manifest.json"))
    src=read(bank.METADATA)["104"]
    seed=104
    m=RunManifest(**src["r1_manifest"])
    parent=Path(m.inputs["parent"])
    check_hashes(parent,src["parent_hashes"])
    if checkpoint_id(parent)!=src["parent_id"]:
        raise ValueError("Wrong frozen update-96 weights")
    original=Path("/previous/banks/B/104/candidates")
    for step in (97,98,99):
        folder=original/f"step-{step:06}"
        expected=spec["original_rows_sha256"][str(step)]
        if read(folder/"bank.json")["rows_sha256"]!=expected or digest(folder/"rows.jsonl")!=expected:
            raise ValueError(f"Preexisting batch {step} has changed")
    for step in (100,101,102,103,104):
        if (original/f"step-{step:06}").exists():
            raise ValueError("A missing original appeared; stop before generation")
    root=Path("/private_out/banks/B")
    args=SimpleNamespace(seed=seed, source_root=Path("/countdown"),input_root=Path("/unused"))
    w=Worker(m,Path("/private_out"),"cuda",None)
    model,tok=w.model_at(parent)
    model.requires_grad_(False)
    new=[]
    for step,puzzles in bank.checked_steps(args,src,range(100,105)):
        groups=w.group(model,tok,puzzles,8,src["parent_id"],"refresh-once",step)
        store_bank(root,"candidates",seed,step,src["parent_id"],groups,origin=bank.origin(src))
        new.append(bank.check_bank(root,seed,step,src["parent_id"],puzzles,bank.origin(src)))
        print(f"verified seed 104, global step {step}",flush=True)
    if [r["global_step"] for r in new]!=list(range(100,105)) or sum(r["responses"] for r in new)!=1280:
        raise ValueError("Incomplete five-batch recovery")
    bank.freeze_json(Path("/private_out/five-batches.json"),dict(cohort=spec["cohort"],seed=104,
                     parent_id=src["parent_id"],responses=1280,steps=new))
if __name__=="__main__":
    main()
