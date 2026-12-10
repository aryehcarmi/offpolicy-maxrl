"""Reserve before launch, then submit only the seven authorized validation recoveries."""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
import operations as op

APP="maxrl-dec10-exploratory-validation-only"
BUDGET={"acarmi":9.,"aryehcarmi":10.}
SEEDS={"acarmi":(102,105),"aryehcarmi":(103,)}
PLANNED_N={"acarmi":3,"aryehcarmi":4}

def plan():
    result={}
    for path in sorted((op.ROOT/"host/interrupted-call-evidence").glob("5-*-B-*-train-a1/diagnostic.json")):
        ev=json.loads(path.read_bytes()); original=op.journal()[ev["job"]]
        ws=original["workspace"]
        if original["state"]!="infrastructure_failure" or original["request"]["seed"] not in SEEDS[ws]:
            raise ValueError("Unexpected interrupted job")
        if ev["updates"]!=32 or not ev["no_validated_endpoint"] or not ev["validation_draw_files"]:
            raise ValueError("Missing verified update-32 checkpoint or partial validation")
        rid=ev["job"][:-1]+"2"
        request={**original["request"],"id":rid,"seconds":3600,"recovery":"set-b-validation-only",
                 "original_training_attempt":ev["job"],"original_checkpoint_id":ev["checkpoint_id"],
                 "recorded_checkpoint_manifest_sha256":hashlib.sha256((path.parent/"checkpoint-sha256.json").read_bytes()).hexdigest(),
                 "completed_validation_puzzles":ev["completed_validation_puzzles"],
                 "validation_draw_files":ev["validation_draw_files"]}
        result[rid]=dict(slot=original["slot"],request=request,workspace=ws,attempt=2,
                         state="reserved",reserved_usd=(3600+300)*op.RESERVE_RATE/3600,estimated_usd=0)
    if {w:sum(a["workspace"]==w for a in result.values()) for w in BUDGET}!=PLANNED_N:
        raise ValueError("Expected seven interrupted validation attempts")
    return result

def reserve():
    with op.guard():
        original=op.journal();planned=plan();now=time.time()
        for w,cap in BUDGET.items():
            existing=[a for a in original.values() if a["workspace"]==w]
            new=sum(a["reserved_usd"] for a in planned.values() if a["workspace"]==w)
            if new>cap:raise ValueError("Recovery grant exceeded")
            slots={a["slot"] for a in planned.values() if a["workspace"]==w}
            if any(a["slot"] in slots and a["attempt"]>=2 for a in existing):
                raise ValueError("Already reserved validation recovery")
            pending=sum(a["reserved_usd"] for a in existing if a["state"] in op.ACTIVE)
            finished=[a for a in existing if a["state"] not in op.ACTIVE]
            charged=sum(a.get("estimated_usd",0) for a in finished)
            bp=op.ROOT/"collected"/w/"billing/latest.json"
            if bp.is_file():
                b=json.loads(bp.read_bytes())
                stop=datetime.fromisoformat(b["full_interval_end"]).timestamp()
                charged=max(charged,b["tagged_reported_usd"]+sum(a.get("estimated_usd",0) for a in finished if a.get("finished",now)>stop))
            if charged+pending+new+1>op.CAP[w]:raise ValueError(f"Combined workspace expense exceeds cap in {w}")
        for rid,a in planned.items():
            op.atomic(op.ATT/(rid+".json"),dict(**a,submitted=now))
    op.export()
    print("Reserved",[(w,round(sum(a["reserved_usd"] for a in planned.values() if a["workspace"]==w),4)) for w in BUDGET])

def spawn(ws):
    if os.environ["MODAL_PROFILE"]!=op.PROFILE[ws]:raise ValueError("Unexpected profile")
    import modal
    if modal.Workspace.from_context().hydrate().name!=ws:raise ValueError("Unexpected authenticated workspace")
    worker=modal.Function.from_name(APP,"run",environment_name="main")
    for rid,planned in plan().items():
        if planned["workspace"]!=ws:continue
        with op.guard():
            path=op.ATT/(rid+".json")
            a=json.loads(path.read_bytes())
            if a["state"]!="reserved" or a["request"]!=planned["request"]:
                raise ValueError("Attempt is no longer an unsubmitted reservation")
            a.update(state="submission_uncertain",submit_started=time.time())
            op.atomic(path,a)
            try:
                handle=worker.spawn(a["request"])
                a.update(state="submitted",handle=handle.object_id)
                print(a["request"]["id"],a["handle"],flush=True)
            except Exception as exc:
                a["reason"]=str(exc)
                raise
            finally:op.atomic(path,a)
    op.export()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("check","reserve","spawn"));p.add_argument("workspace",nargs="?")
    a=p.parse_args()
    if a.action=="check":print("Verified local recovery manifest",len(plan()))
    elif a.action=="reserve":reserve()
    else:spawn(a.workspace)
