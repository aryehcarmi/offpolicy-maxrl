"""Local supervisor for one Eastern night. All cloud submissions go through the budget journal."""
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from operations import ACTIVE, ATT, CAP, PROFILE, CUTOFF, END, B_END, PYTHON, ROOT, atomic, export, journal, launch, poll, rows
from start_banks import lane

CODE=ROOT/"code"
REPORT_PY=str(ROOT.parents[2]/"offpolicy-maxrl/.venv/bin/python")
HEART=ROOT/"supervisor-status.json"
tasks={}
started_tasks={}
TASKLOG=ROOT/"supervisor-tasks.log"
def nowiso():
    return datetime.now().astimezone().isoformat()

def start_local(name, argv, seconds, env=None):
    proc=tasks.get(name)
    if proc and proc.poll() is None:
        return
    now=time.time()
    if now-started_tasks.get(name,0)<seconds:
        return
    with TASKLOG.open("a") as log:
        tasks[name]=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1",**(env or {})})
    started_tasks[name]=now

def jobs():
    return {a["slot"]:a for a in sorted(journal().values(),key=lambda a:a["attempt"])}

def read(path, fallback):
    if not path.is_file(): return fallback
    return json.loads(path.read_bytes())

def verified_control(seed, workspace, arm, checkpoint_id):
    base=ROOT/"collected"/workspace
    if arm=="C":
        if (seed, workspace)!=(105, "acarmi"):
            return False
        receipt=read(base/"count105-recovery.json",{})
        if receipt.get("source_lane")!="a1":
            return False
    else:
        receipt=read(base/"staged-controls"/f"{seed}-{arm}.json",{})
        if receipt.get("workspace")!=workspace:
            return False
    return (receipt.get("verified") is True and receipt.get("source_job")==f"cd-{seed}-{arm}"
            and receipt.get("seed")==seed and bool(checkpoint_id) and receipt.get("checkpoint_id")==checkpoint_id)

def shortlist(states, decisions, notes):
    parity_slot=next(r["id"] for r in rows if r["action"]=="parity")
    parity=states.get(parity_slot,{})
    parity_result=parity.get("record",{}).get("result",{}) if parity.get("state")=="complete" else {}
    choices=[]
    for row in rows:
        slot=row["id"]; seed=row["seed"]; arm=row["rule"]; action=row["action"]; bank=row["candidate_set"]
        prior=states.get(slot)
        if prior and (prior["state"]!="infrastructure_failure" or prior["attempt"]>=2): continue
        if notes.get(slot,{}).get("status") in ("reused","skipped","blocked"): continue
        pref=None; extra={}; seconds=3300; rank=900
        if action=="generate":
            pref=lane(seed); seconds=5100; rank=1
        elif action=="parity":
            pref="acarmi"; seconds=2400; rank=0
        elif row["task"]=="sorting" and action=="train":
            if row["priority"]==1:
                rank=4
            elif bank=="tune":
                rank=5; seconds=2200
            elif bank=="fixed":
                rate=decisions.get("tuning",{}).get("Oracle-own",{}).get("rate")
                if not rate: continue
                if arm=="Fresh" and (rate==1e-4 or (rate==1e-6 and seed<=203)):
                    notes[slot]={"status":"reused","reason":f"Frozen same-rate Fresh result available at {rate:g} for seed {seed}"}
                    continue
                extra["rate"]=rate
                rank=6
            else:
                rank=9 if row["refresh"]==16 else 70
        elif row["task"]=="sorting" and action=="confirm":
            candidates=decisions.get("sort_confirm",[])
            if not candidates: continue
            if bank=="control":
                if arm=="Fresh" and not any(c["rate"]==1e-4 and c["tracking"] for c in candidates):
                    continue
                extra.update(baseline_replay=True,rate={"C":1e-6,"Fresh":1e-4}[arm])
                rank=2; seconds=4200
            else:
                parent_slot=slot.rsplit("-",1)[0]+"-train"
                parent=states.get(parent_slot,{})
                if arm=="Fresh" and row["rate"]=="selected" and seed<=203 and not parent and any(c["tracking"] and c["rate"]==1e-6 for c in candidates):
                    extra.update(baseline_replay=True,rate=1e-6)
                    choices.append((2,slot,row,None,4200,extra))
                    continue
                matching=next((c for c in candidates if parent_slot in c["training_slots"]),None)
                if not matching and arm=="Fresh" and parent and any(
                        c["tracking"] and c["rate"]==parent["request"]["rate"] for c in candidates):
                    matching=True
                if not matching or parent.get("state")!="complete":
                    continue
                req=parent["request"]
                pref=parent["workspace"]; extra.update(parent="/overnight/runs/"+req["id"],training_id=req["id"],rate=req["rate"])
                seconds=900; rank=1
        elif row["task"]=="countdown" and action=="train":
            if not parity_result:
                if parity and parity["state"] not in ACTIVE and parity["state"] not in ("infrastructure_failure","complete"):
                    notes[slot]={"status":"blocked","reason":"Seed 101 failed the frozen Count step-length parity check; see its attempt receipt."}
                continue
            if bank=="B":
                b=read(ROOT/f"banks/B/{seed}/collection.json",{})
                if not b.get("verified") or not b.get("ready_before_0330"):
                    if time.time()>B_END+600 and (b.get("verified") or not all(
                        states.get(r["id"],{}).get("state") in ("complete",*ACTIVE) for r in rows
                        if r["action"]=="generate" and r["seed"]==seed)):
                        notes[slot]={"status":"skipped","reason":"No qualifying complete short-lag bank by 03:30 Eastern."}
                    continue
            pref=lane(seed); extra["parity_receipt"]=parity_result; seconds=4500
            rank=12 if bank=="B" else 18
            if bank=="B" and arm=="Count" and row["rate"]=="1e-6": rank=10
        elif row["task"]=="countdown" and action in ("test","fresh-panel"):
            needs=decisions.get("countdown_confirm",[])
            if bank=="control":
                if not needs: continue
                extra.update(baseline_arm="C" if arm=="C" else "F32",rate=1e-6 if arm=="C" else 9e-6)
                footprint=read(ROOT/"collected"/lane(seed)/"native-input-inventory.json",{}).get(str(seed),{}).get("baselines",{}).get(extra["baseline_arm"],{})
                if "available_with_manifest" not in footprint: continue
                if not footprint["available_with_manifest"] and not verified_control(seed,lane(seed),extra["baseline_arm"],footprint.get("checkpoint_id")):
                    continue
            else:
                winner=decisions.get("countdown_winners",{}).get(bank)
                if not winner or (action=="fresh-panel" and bank not in needs): continue
                parent=winner["parents"][str(seed)]
                extra.update(training_id=parent["attempt"],rule=winner["rule"],rate=winner["rate"])
                pref=parent["workspace"]
            pref=pref or lane(seed)
            rank=1 if action=="fresh-panel" else 2; seconds=9300
        else: continue
        choices.append((rank,slot,row,pref,seconds,extra))
    # Preserve headroom until mandatory training and its Countdown selection have had admission.
    mandatory=[r for r in rows if (r["action"]=="train" and r["refresh"]!=8)
               or (r["action"]=="test" and r["task"]=="countdown")]
    if any(r["id"] not in states and notes.get(r["id"],{}).get("status") not in ("reused","skipped","blocked") for r in mandatory):
        choices=[c for c in choices if c[0]!=70]
    return sorted(choices,key=lambda x:(x[0],x[2]["priority"], x[2]["rate"] if x[2]["rate"] else "",x[1]))

def cycle():
    poll()
    states=jobs()
    for workspace,seeds in [("acarmi",["101","102","105"]),("aryehcarmi",["103","104"])]:
        if not all(read(ROOT/f"banks/B/{s}/collection.json",{}).get("verified") for s in seeds):
            start_local("banks-"+workspace,[PYTHON,str(CODE/"banks/collect.py"),"--seed",*seeds],300,{"MODAL_PROFILE":PROFILE[workspace]})
    start_local("collection",[PYTHON,str(CODE/"replay/collect.py")],1800)
    decisions_path=ROOT/"report/decisions.json"
    notes=read(ROOT/"decisions.json",{})
    start_local("report",[REPORT_PY,str(CODE/"readout.py")],100)
    choices=shortlist(states,read(decisions_path,{}),notes)
    submitted=0
    if time.time()<CUTOFF:
        counts={ws:sum(a["workspace"]==ws and a["state"] in ACTIVE for a in states.values()) for ws in CAP}
        for rank,slot,row,pref,seconds,extra in choices:
            # Small admission queue on top of the ten GPU slots, to preserve room for conditional tests.
            lanes=[pref] if pref else sorted(CAP,key=lambda w:(counts[w], sum(a["reserved_usd"] for a in states.values() if a["workspace"]==w)/CAP[w]))
            for ws in lanes:
                if counts[ws]>=(12 if rank<=3 else 10): continue
                a=launch(row,ws,seconds,extra)
                if a:
                    submitted+=1; counts[ws]+=1; states[slot]=a; break
    else:
        for row in rows:
            if row["id"] not in states and row["id"] not in notes:
                why="Launch cutoff reached before an available workspace slot, budget, or required inputs."
                if row["action"] in ("test","confirm","fresh-panel"):
                    why="Conditional scoring was not submitted before 04:30 Eastern; consult report/decisions.json for qualifying morning follow-ups."
                notes[row["id"]]={"status":"skipped","reason":why}
    atomic(ROOT/"decisions.json",notes)
    export()
    active=sum(a["state"] in ACTIVE for a in states.values())
    atomic(HEART,dict(pid=os.getpid(),updated=nowiso(),active=active,submissions_this_cycle=submitted,
                      total_attempts=len(journal()),launch_cutoff="04:30 Eastern",gpu_deadline="07:00 Eastern"))
    return active

def main():
    with (ROOT/".supervisor.lock").open("a+") as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return
        while True:
            try:
                active=cycle()
                if (time.time()>CUTOFF and active==0) or time.time()>=END:
                    break
            except Exception:
                traceback.print_exc()
            if time.time()>=END: break
            time.sleep(max(1,min(105,END-time.time())))
        # Refresh the final local report immediately after all receipts are terminal.
        poll()
        export()
        subprocess.run([REPORT_PY,str(CODE/"readout.py")],check=True,timeout=110)
        subprocess.run([PYTHON,str(CODE/"replay/collect.py")],timeout=1200)
        unresolved=[k for k,a in journal().items() if a["state"] in ACTIVE]
        atomic(HEART,dict(pid=os.getpid(),updated=nowiso(),state="provider status unresolved" if unresolved else "closed",
                          unresolved=unresolved,total_attempts=len(journal())))
        print("Sweep closed",nowiso(),flush=True)

if __name__=="__main__":
    main()

