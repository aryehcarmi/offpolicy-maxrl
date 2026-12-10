"""Finish only a verified, interrupted Set B validation at update 32."""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

from maxrl.data import digest
from maxrl.lag_runtime import check_hashes, publish, read
from maxrl.model import checkpoint_id
from maxrl.rollout import stream_seed
from maxrl.schema import read_responses
from worker import LABEL, make_worker, safe_id, set_metrics


def reuse_chunks(req, parent, out, w):
    n=req["completed_validation_puzzles"]
    if n not in range(8,129,8):
        raise ValueError("Expected a nonempty verified archived validation prefix")
    hashes=req["validation_draw_files"]
    relative=[f"validation/000032-draws/{i:06}.jsonl" for i in range(0,n,8)]
    if set(relative)!=set(hashes):
        raise ValueError("Archived chunk inventory differs from the interrupted-call receipt")
    pool=f"lag-window-v1/countdown/{req['seed']}/validation/4//{w.identity}"
    prng=stream_seed(req["seed"],"lag-window-v1","countdown","validation",4,"")
    for i,rel in enumerate(relative):
        source=parent/rel
        if digest(source)!=hashes[rel]:
            raise ValueError(f"Archived chunk hash changed: {rel}")
        examples=list(read_responses(source))
        puzzles=w.validation[i*8:i*8+8]
        if len(examples)!=64:
            raise ValueError(f"Truncated validation chunk: {rel}")
        for j,r in enumerate(examples):
            p=puzzles[j//8]
            expected=f"{pool}/{p.puzzle_id}/{stream_seed(prng,p.puzzle_id)}/{j%8}"
            if (r.checkpoint_id,r.puzzle_id,r.pool,r.sample_id)!=(w.identity,p.puzzle_id,pool,expected):
                raise ValueError(f"Validation row has the wrong original draw identity: {rel}, row {j}")
        target=out/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)


def finish(req):
    start=time.monotonic()
    runid=safe_id(req["id"])
    oldid=safe_id(req["original_training_attempt"])
    if not oldid.endswith("-a1") or runid!=oldid[:-1]+"2" or req["candidate_set"]!="B" or req["action"]!="train":
        raise ValueError("Expected a second attempt at validation on one named original training endpoint")
    vol=Path("/overnight")
    parent=vol/"runs"/oldid
    out=vol/"runs"/runid
    out.mkdir(parents=True,exist_ok=True)
    with (out/"validation-recovery-started.json").open("x") as f:
        json.dump(req,f,sort_keys=True)
    result={k:req[k] for k in ("id","action","candidate_set","rate","rule","seed")}
    result.update(label=LABEL,original_training_attempt=oldid,training_id=oldid,updates=32,optimizer_uses=8192,
                  new_training_updates=0,status="failed",generated_responses=0)
    try:
        old=read(vol/"receipts"/oldid/"request.json")
        if any(old[k]!=req[k] for k in ("seed","rule","rate","candidate_set","action","step")):
            raise ValueError("Attempt metadata differs from the interrupted training run")
        if (parent/"validation/000032.json").exists():
            raise ValueError("The original validation endpoint is already recorded")
        identity=f"dec10-overnight/{oldid}/step-000032"
        if identity!=req["original_checkpoint_id"] or checkpoint_id(parent/"checkpoint")!=identity:
            raise ValueError("Original checkpoint does not match the recorded final update")
        if digest(parent/"checkpoint-sha256.json")!=req["recorded_checkpoint_manifest_sha256"]:
            raise ValueError("Final checkpoint manifest no longer matches the archived producer manifest")
        hashes=read(parent/"checkpoint-sha256.json")
        check_hashes(parent/"checkpoint",hashes)
        w,_=make_worker(req,Path("/countdown"),vol,out)
        w.identity=identity;w.sampler_id=w.parent_id;w.step=32
        # Restore counters for the endpoint record; never call the training routine.
        hb=read(parent/"heartbeat.json")
        for key in w.totals:
            if key in hb:w.totals[key]=hb[key]
        if w.totals["responses"]!=8192:
            raise ValueError("Final training heartbeat lacks the 8192-response endpoint")
        reuse_chunks(req,parent,out,w)
        # A normal winner-scoring job expects checkpoint under the attempt which
        # owns result.json. Independent copies of the verified bytes survive reloads.
        shutil.copytree(parent/"checkpoint",out/"checkpoint")
        shutil.copyfile(parent/"checkpoint-sha256.json",out/"checkpoint-sha256.json")
        check_hashes(out/"checkpoint",hashes)
        model,tok=w.model_at(out/"checkpoint")
        w.evaluate(model,tok,32,"validation")
        result.update(checkpoint_id=identity,status="complete",generated_before_interruption=req["completed_validation_puzzles"]*8)
        set_metrics(result,read(out/"validation/000032.json"),"validation",identity)
        result["evaluation_responses_total"]=result["generated_responses"]
        result["generated_responses"]-=result["generated_before_interruption"]
        result["checkpoint_manifest_sha256"]=req["recorded_checkpoint_manifest_sha256"]
        result["validation_sha256"]=digest(out/"validation/000032.json")
        result["reused_chunks"]=len(req["validation_draw_files"])
    except Exception as exc:
        result.update(status="numerical_failure" if isinstance(exc,FloatingPointError) else "failed",
                      failure_type=type(exc).__name__,failure=str(exc))
        raise
    finally:
        result["elapsed_seconds"]=time.monotonic()-start
        publish(out/"result.json",result)
    return result

if __name__=="__main__":
    print(json.dumps(finish(read(sys.argv[1])),allow_nan=False),flush=True)
