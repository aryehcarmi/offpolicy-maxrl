"""Reservation journal and workspace-specific isolated calls."""
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from plan import ROOT, fields, rows

ATT=ROOT/"attempts"
ATT.mkdir(exist_ok=True)
CAP={"acarmi":105.0,"aryehcarmi":50.0}
PROFILE={"acarmi":"acarmi","aryehcarmi":"profile-secondary"}
RATE=1.2126
RESERVE_RATE=1.30
CUTOFF=datetime.fromisoformat("2026-12-10T04:30:00-05:00").timestamp()
END=datetime.fromisoformat("2026-12-10T07:00:00-05:00").timestamp()
B_END=datetime.fromisoformat("2026-12-10T03:30:00-05:00").timestamp()
ACTIVE={"reserved","submitted","submission_uncertain"}
PYTHON=str(Path.home()/".local/share/uv/tools/modal/bin/python")

def atomic(path,obj):
    temp=path.with_suffix(path.suffix+".new")
    temp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
    temp.replace(path)

@contextmanager
def guard():
    with (ROOT/".dispatcher.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield

def journal():
    return {p.stem:json.loads(p.read_bytes()) for p in ATT.glob("*.json")}

def transport(workspace,cmd,data):
    p=subprocess.run([PYTHON,str(Path(__file__).with_name("lane.py")),cmd],
        input=json.dumps(data),capture_output=True,text=True,timeout=55,
        env={**os.environ,"MODAL_PROFILE":PROFILE[workspace],"MODAL_ENVIRONMENT":"main","PYTHONDONTWRITEBYTECODE":"1"})
    if p.returncode:
        raise RuntimeError(p.stderr[-1600:] or "transport error")
    return json.loads(p.stdout)

def launch(row,workspace,seconds,extra=None):
    with guard():
        now=time.time()
        if now>=CUTOFF:
            return None
        attempts=journal()
        prior=[a for a in attempts.values() if a["slot"]==row["id"]]
        if prior and (len(prior)!=1 or prior[0]["state"]!="infrastructure_failure"):
            return None
        seconds=min(seconds,int(END-now-300))
        if seconds<60:
            return None
        # Includes container start and stop allowance and headroom above the A10 tariff.
        reserved=(seconds+300)*RESERVE_RATE/3600
        lane_attempts=[a for a in attempts.values() if a["workspace"]==workspace]
        reserves=sum(a["reserved_usd"] for a in lane_attempts if a["state"] in ACTIVE)
        completed=[a for a in lane_attempts if a["state"] not in ACTIVE]
        completed_cost=sum(a["estimated_usd"] for a in completed)
        bill_path=ROOT/"collected"/workspace/"billing/latest.json"
        if bill_path.exists():
            bill=json.loads(bill_path.read_bytes())
            through=datetime.fromisoformat(bill["full_interval_end"]).timestamp()
            newer=sum(a["estimated_usd"] for a in completed if a.get("finished",now)>through)
            completed_cost=max(completed_cost,float(bill["tagged_reported_usd"])+newer)
        charges=reserves+completed_cost
        if charges+reserved+1.0>CAP[workspace]:
            return None
        index=len(prior)+1
        ident=row["id"]+f"-a{index}"
        kind="sorting" if row["task"]=="sorting" else ("banks" if row["action"]=="generate" else "replay")
        req={**row,"id":ident,"kind":kind,"arm":row["rule"],"seconds":seconds,**(extra or {})}
        req["rate"]=float(req["rate"]) if req["rate"] not in ("","selected","frozen") else req["rate"]
        if kind=="banks":
            req["shard"]=int(row["id"].split("-s")[-1])
        a=dict(slot=row["id"],request=req,workspace=workspace,attempt=index,state="reserved",
               submitted=now,reserved_usd=reserved,estimated_usd=0)
        path=ATT/(ident+".json")
        atomic(path,a)
        try:
            reply=transport(workspace,"spawn",req)
            a.update(state="submitted",handle=reply["handle"])
        except Exception as exc:
            a.update(state="submission_uncertain",reason=str(exc))
        atomic(path,a)
        print(ident,workspace,a["state"],a.get("handle",a.get("reason","")),flush=True)
        return a

def poll():
    with guard():
        attempts=journal()
        for lane in CAP:
            uncertain=[k for k,a in attempts.items() if a["workspace"]==lane and a["state"] in ("reserved","submission_uncertain")]
            if uncertain:
                try:
                    for k,handle in transport(lane,"recover",uncertain).items():
                        attempts[k].update(state="submitted",handle=handle)
                        atomic(ATT/(k+".json"),attempts[k])
                except Exception as exc:
                    print("recover",lane,str(exc)[:300],flush=True)
            pending={k:a["handle"] for k,a in attempts.items() if a["workspace"]==lane and a["state"]=="submitted"}
            if not pending:
                continue
            try:
                answers=transport(lane,"poll",pending)
            except Exception as exc:
                print("poll",lane,str(exc)[:300],flush=True)
                continue
            for k,reply in answers.items():
                if not reply.get("finished"):
                    continue
                a=attempts[k]
                record=reply["record"]
                status=record.get("status","failed")
                if status=="duplicate":
                    a.update(handle=record["original_handle"])
                else:
                    reason=record.get("error_tail",record.get("reason",""))
                    if status=="failed" and any(s in reason.lower() for s in ["non-finite","nonfinite","floatingpointerror","numerical_failure"]):
                        status="numerical_failure"
                    if status in ("failed","provider_failure") and any(s in reason.lower() for s in ["preempted","container was terminated","worker was lost","connection reset by peer"]):
                        status="infrastructure_failure"
                    gpu=record.get("gpu_seconds")
                    # Charge a conservative allowance even on short functions. If metering is absent, charge the full reservation.
                    estimate=min(a["reserved_usd"],(gpu+85)*RESERVE_RATE/3600) if gpu is not None else a["reserved_usd"]
                    a.update(state=status,record=record,estimated_usd=estimate,reason=reason,finished=time.time())
                    print(k,status,str(reason)[-240:],flush=True)
                atomic(ATT/(k+".json"),a)
    export()

def export():
    with guard():
        state={a["slot"]:a for a in sorted(journal().values(),key=lambda a:a["attempt"])}
        notes_path=ROOT/"decisions.json"
        notes=json.loads(notes_path.read_bytes()) if notes_path.exists() else {}
        target=ROOT/"runs.csv"
        temp=target.with_suffix(".tmp")
        with temp.open("w",newline="") as dst:
            w=csv.DictWriter(dst,fieldnames=fields)
            w.writeheader()
            for row in rows:
                a=state.get(row["id"])
                decision=notes.get(row["id"],{})
                if not a:
                    w.writerow(dict(row,status=decision.get("status","planned"),reason=decision.get("reason","")))
                    continue
                record=a.get("record",{})
                r=record.get("result",{})
                val=r.get("validation") or {}
                test=r.get("test") or {}
                if a["request"]["kind"]=="replay":
                    endpoint=r if row["action"] in ("train","test") else {}
                    if row["action"]=="train": val=endpoint
                    elif row["action"]=="test": test=endpoint
                w.writerow(dict(row,status=a["state"],workspace=a["workspace"],attempt=a["attempt"],handle=a.get("handle",""),
                      reason=str(a.get("reason",""))[-450:],generated_responses=r.get("generated_responses",2048 if a["request"]["kind"]=="banks" and a["state"]=="complete" else ""),
                      gpu_seconds=record.get("gpu_seconds",""),reserved_usd=a["reserved_usd"],estimated_usd=a["estimated_usd"],
                      validation_pass1=val.get("pass1",""),validation_pass8=val.get("pass8",""),test_pass1=test.get("pass1",""),test_pass8=test.get("pass8","")))
        temp.replace(target)

if __name__=="__main__":
    if sys.argv[1]=="start":
        for i,row in enumerate(r for r in rows if r["priority"]==1 and r["action"]=="train"):
            launch(row,"acarmi" if i%2==0 else "aryehcarmi",3300)
        export()
    elif sys.argv[1]=="poll":
        poll()

