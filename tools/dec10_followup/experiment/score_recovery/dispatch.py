"""Bind selection and inputs, then reserve and dispatch registered Countdown scoring calls."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from statistics import fmean
from pathlib import Path
from datetime import datetime

HERE=Path(__file__).resolve().parent
CODE=HERE.parent
sys.path[:0]=[str(CODE),str(CODE/"replay_recovery")]
import operations as op
from dispatch_countdown import budget as estimated_budget, BANK_SLOT, RESERVATION as TRAIN_RESERVATION, training_rows

APP="maxrl-dec10-exploratory-replay-score-recovery"
SECONDS=9300
RESERVATION=(SECONDS+300)*op.RESERVE_RATE/3600
SCORE_BUDGET_MARGIN=1.00
TERMINAL={"complete","failed","numerical_failure","infrastructure_failure","provider_failure","timeout","cancelled"}
SCORE_ROWS=[r for r in op.rows if r["task"]=="countdown" and r["action"] in ("test","fresh-panel")]
TRAIN=[r for r in op.rows if r["task"]=="countdown" and r["action"]=="train"]
AFFINITY={101:"acarmi",102:"acarmi",103:"aryehcarmi",104:"aryehcarmi",105:"acarmi"}
SEEDS=set(range(101,106))


def read(path):
    return json.loads(path.read_bytes())


def budget(workspace, attempts):
    # Use the whole workspace's closed-hour bill once two hourly snapshots agree.
    # Until the sampler recovery has a reservation, retain the training budget rule.
    directory = op.ROOT / "collected" / workspace / "billing"
    if BANK_SLOT + "-a2" not in attempts or not (directory / "latest.json").is_file():
        return estimated_budget(workspace, attempts)
    latest = read(directory / "latest.json")
    end = datetime.fromisoformat(latest["full_interval_end"])
    prefix = end.strftime("%Y%m%dT%H")
    snapshots = [directory / (prefix + suffix) for suffix in ("00Z.json", "30Z.json")]
    fields = ("workspace", "status", "currency", "full_interval_end", "all_workspace_reported_usd")
    if latest["workspace"] != workspace or latest["status"] != "ok" or latest["currency"] != "USD":
        return estimated_budget(workspace, attempts)
    for path in snapshots:
        if not path.is_file():
            return estimated_budget(workspace, attempts)
        snapshot = read(path)
        if any(snapshot.get(k) != latest[k] for k in fields):
            return estimated_budget(workspace, attempts)
    through = end.timestamp()
    used = float(latest["all_workspace_reported_usd"])
    for a in attempts.values():
        if a["workspace"] != workspace:
            continue
        if a["state"] in op.ACTIVE or not a.get("finished"):
            used += a["reserved_usd"]
        elif a["finished"] > through:
            # The local finish timestamp is at or after the actual worker exit.
            # Keep the startup/shutdown allowance for each overlapping call.
            overlap = (a["finished"] - through + 300) * op.RESERVE_RATE / 3600
            used += min(a["reserved_usd"], overlap)
    return op.CAP[workspace] - used


def terminal_grid(bank, attempts):
    if bank=="A":
        repeat={r["id"] for r in TRAIN if r["candidate_set"]=="A" and r["seed"] in (101,102)}
        expected=8
    else:
        repeat={p.parent.name[:-3] for p in (op.ROOT/"host/interrupted-call-evidence").glob("5-*-B-*-train-a1/diagnostic.json")}
        expected=7
    if len(repeat)!=expected:
        return False
    for row in TRAIN:
        if row["candidate_set"]!=bank:
            continue
        retry=attempts.get(row["id"]+"-a2")
        if row["id"] in repeat and retry is None:
            return False
        a=retry or attempts.get(row["id"]+"-a1",{})
        if a.get("state") not in TERMINAL or a.get("state")=="infrastructure_failure" and retry is None:
            return False
    return True


def binding(bank, attempts, decision):
    if not terminal_grid(bank,attempts):
        return None
    winner=decision["countdown_winners"].get(bank)
    if not winner:
        return None
    if len(winner.get("ties",[]))!=1 or set(map(int,winner["parents"]))!=SEEDS:
        return None
    # The report may be one refresh behind the last worker receipt. Independently
    # rank every five-seed configuration again using only those final validations.
    by_config={}
    for row in TRAIN:
        if row["candidate_set"]!=bank:continue
        records=[a for a in attempts.values() if a["slot"]==row["id"]]
        trial=max(records,key=lambda a:a["attempt"])
        if trial["state"]!="complete":continue
        metrics=trial.get("record",{}).get("result",{})
        if metrics.get("panel")!="validation" or metrics.get("status")!="complete":continue
        by_config.setdefault((row["rule"],float(row["rate"])),{})[row["seed"]]=metrics["pass1"]
    ranked={k:fmean(v.values()) for k,v in by_config.items() if set(v)==SEEDS}
    if not ranked:return None
    top=max(ranked.values())
    best=[k for k,v in ranked.items() if v==top]
    if best!=[(winner["rule"],winner["rate"])] or abs(top-winner["mean_validation_pass1"])>1e-10:return None
    members={}
    scores=[]
    for seed,parent in winner["parents"].items():
        a=attempts.get(parent["attempt"],{})
        result=a.get("record",{}).get("result",{})
        expected=(int(seed),bank,winner["rule"],winner["rate"])
        if (a.get("state")!="complete" or parent.get("workspace")!=a.get("workspace") or
            tuple(result.get(k) for k in ("seed","candidate_set","rule","rate"))!=expected or
            result.get("status")!="complete" or result.get("panel")!="validation" or not result.get("checkpoint_id")):
            return None
        members[seed]=parent["attempt"]
        scores.append(result["pass1"])
    if abs(sum(scores)/5 - winner["mean_validation_pass1"])>1e-10:
        raise ValueError("Validation winner and seed scores disagree")
    return dict(bank=bank, grid_terminal=True, rule=winner["rule"], rate=winner["rate"], parents=members)


def result_finished(row, attempts):
    found=[a for a in attempts.values() if a["slot"]==row["id"]]
    if not found:
        return False
    a=max(found,key=lambda a:a["attempt"])
    return a["state"] in TERMINAL and (a["state"]!="infrastructure_failure" or a["attempt"]==2)


def eligible(attempts):
    decision=read(op.ROOT/"report/decisions.json")
    selections={b:binding(b,attempts,decision) for b in ("A","B")}
    qualified=set()
    for detail in decision["countdown_confirmation_details"]:
        bank=detail["candidate_set"]
        selected=selections.get(bank)
        if bank in decision["countdown_confirm"] and selected and (
            detail["rule"], detail["rate"], {s:p["attempt"] for s,p in detail["parents"].items()}
        ) == (selected["rule"], selected["rate"], selected["parents"]):
            qualified.add(bank)
    # Preserve both original five-seed comparisons before reserving the independent confirmations.
    allowed_fresh=bool(qualified) and all(terminal_grid(b,attempts) for b in ("A","B")) and all(
        result_finished(r,attempts) for r in SCORE_ROWS if r["action"]=="test" and selections.get(r["candidate_set"]))
    out=[]
    for row in sorted(SCORE_ROWS,key=lambda r:(r["action"]!="test",r["candidate_set"]=="control",r["rule"]=="Fresh",r["id"])):
        action=row["action"]
        seed=row["seed"]
        bank=row["candidate_set"]
        if action=="fresh-panel" and not allowed_fresh:
            continue
        rec=dict(row,kind="replay",seconds=SECONDS,qualified_banks=sorted(qualified))
        if bank=="control":
            arm="F32" if row["rule"]=="Fresh" else "C"
            orig=read(CODE/f"replay/reference/{seed}/reference.json")["baselines"][arm]
            rec.update(rate=9e-6 if arm=="F32" else 1e-6,baseline_arm=arm,checkpoint_id=orig["checkpoint_id"])
            origin=AFFINITY[seed]
        else:
            selection=selections.get(bank)
            if not selection or action=="fresh-panel" and bank not in qualified:
                continue
            parent=selection["parents"][str(seed)]
            a=attempts[parent]
            result=a["record"]["result"]
            rec.update(selection=selection,rule=selection["rule"],rate=selection["rate"],training_id=parent,
                       policy_attempt=result.get("original_training_attempt",parent),checkpoint_id=result["checkpoint_id"])
            origin=a["workspace"]
        rec.update(training_workspace=origin,arm=rec["rule"])
        out.append((row,rec))
    return out


def score_allocation(row, req, attempts):
    old=sorted([a for a in attempts.values() if a["slot"]==row["id"]],key=lambda a:a["attempt"])
    if old:
        last=old[-1]
        if last["state"]=="reserved":
            if last["request"]["checkpoint_id"]!=req["checkpoint_id"]:
                raise ValueError("A reserved checkpoint identity changed")
            return last
        if len(old)!=1 or last["state"]!="infrastructure_failure":
            return None
        req["retry_of"]=last["request"]["id"]
    req["id"]=row["id"]+f"-a{len(old)+1}"
    src=req["training_workspace"]
    # The failed scorer's workspace holds the already-generated test batches.
    preferred=old[-1]["workspace"] if old else src
    for lane in (preferred, next(w for w in op.CAP if w!=preferred)):
        available=budget(lane,attempts)
        if lane=="aryehcarmi":
            missing=sum(r["id"]+"-a1" not in attempts for r in training_rows("B"))
            closure=op.ROOT/"extension/training-status.json"
            if missing and not (closure.is_file() and read(closure).get("state")=="seed 104 generation failed"):
                available-=missing*TRAIN_RESERVATION
        if available >= RESERVATION+SCORE_BUDGET_MARGIN:
            req.update(scoring_workspace=lane,mirrored=src!=lane)
            return dict(slot=row["id"],request=req,workspace=lane,training_workspace=src,
                        attempt=len(old)+1,state="reserved",submitted=time.time(),reserved_usd=RESERVATION,
                        estimated_usd=0,recovery_scope="validation-selected Countdown scores")
    return None


def transport(mode, workspace, q, directory=None):
    cmd=[sys.executable,str(HERE/"weights.py"),mode]
    if directory:
        cmd+=["--directory",str(directory)]
    cp=subprocess.run(cmd,input=json.dumps(q),capture_output=True,text=True,timeout=1200,
            env={**os.environ,"MODAL_PROFILE":op.PROFILE[workspace],"MODAL_ENVIRONMENT":"main","PYTHONDONTWRITEBYTECODE":"1"})
    if cp.returncode:
        raise RuntimeError(cp.stderr[-550:] or f"{mode} failed")
    return json.loads(cp.stdout)


def prepare(q):
    target=q["scoring_workspace"]
    source=q["training_workspace"]
    rec=transport("head",source,q)
    if q["mirrored"]:
        cache=op.ROOT/"collected"/target/"score-mirrors"/(rec["parent"]+".json")
        cached=read(cache) if cache.is_file() else None
        if cached != rec:
            with tempfile.TemporaryDirectory(prefix="dec10-selected-policy-") as tmp:
                obtained=transport("get",source,q,tmp)
                if rec!=obtained or transport("put",target,q,tmp)!=rec:
                    raise ValueError("Mirrored model and receipt disagree")
            cache.parent.mkdir(parents=True,exist_ok=True)
            op.atomic(cache,rec)
    q["checkpoint_manifest_sha256"]=rec["checkpoint_manifest_sha256"]


def process(account, submit, limit):
    if submit:
        import modal
        if os.environ.get("MODAL_PROFILE")!=op.PROFILE[account] or modal.Workspace.from_context().hydrate().name!=account:
            raise ValueError("Expected the reserved scoring workspace")
    count=0
    with op.guard():
        selection=eligible(op.journal())
    for row, original in selection:
        if count>=limit:break
        with op.guard():
            attempts=op.journal()
            a=score_allocation(row,dict(original),attempts)
            if not a or a["workspace"]!=account or time.time()<a.get("prepare_retry_at",0):
                continue
            q=a["request"]
            dest=op.ATT/(q["id"]+".json")
            if submit and not dest.exists():
                op.atomic(dest,a)
        print(("prepare" if submit else "eligible"),q["id"],q["training_workspace"],"to",account,flush=True)
        count+=1
        if not submit:continue
        locks=op.ROOT/"host/score-locks";locks.mkdir(exist_ok=True)
        with (locks/(q["id"]+".lock")).open("a") as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if read(dest)["state"]!="reserved":continue
            try:
                prepare(q)
            except Exception as exc:
                with op.guard():
                    a=read(dest)
                    a.update(reason="Score input preparation: "+str(exc),prepare_retry_at=time.time()+300)
                    op.atomic(dest,a)
                print(q["id"],a["reason"],flush=True)
                continue
            with op.guard():
                a=read(dest)
                if a["state"]!="reserved":continue
                latest={r["id"]:k for r,k in eligible(op.journal())}
                if row["id"] not in latest or latest[row["id"]]["checkpoint_id"]!=q["checkpoint_id"]:
                    raise RuntimeError("Selection changed during input binding")
                fn=modal.Function.from_name(APP,"run",environment_name="main").hydrate()
                a.update(state="submission_uncertain",request=q,submit_started=time.time(),reason="")
                op.atomic(dest,a)
                try:
                    handle=fn.spawn(q)
                    a.update(state="submitted",handle=handle.object_id)
                except Exception as exc:
                    a["reason"]=str(exc)
                    raise
                finally:
                    op.atomic(dest,a)
                print(q["id"],a["state"],a.get("handle"),flush=True)
    if submit:op.export()
    print(json.dumps({"eligible_for_workspace_this_pass":count,"workspace":account}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("inspect","submit"))
    parser.add_argument("--workspace",required=True,choices=op.CAP)
    parser.add_argument("--limit",type=int,choices=range(1,31),default=5)
    a=parser.parse_args()
    process(a.workspace,a.mode=="submit",a.limit)
