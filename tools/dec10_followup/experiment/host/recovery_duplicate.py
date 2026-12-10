"""Resolve a self-referential Modal reply using the registered attempt and durable endpoint."""
import hashlib
import json
import math
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from statistics import fmean

ROOT=Path(__file__).resolve().parents[2]
TERMINAL={"SUCCESS","TERMINATED","TIMEOUT","FAILURE","INIT_FAILURE"}


def document(value):
    return (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def panel(req):
    refs=ROOT/"code/replay/reference"
    if req["action"]=="train":
        data=json.loads((refs/str(req["seed"])/"baseline.json").read_bytes())["rows"]
        return "validation/000032.json","validation",data,8
    source="original-test.json" if req["action"]=="test" else "untouched-panel.json"
    return "sealed/test.json",req["action"],json.loads((refs/source).read_bytes())["puzzles"],16


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def check_endpoint(req,raw,endpoint):
    _,label,expected,draws=panel(req)
    identity=req.get("checkpoint_id") or req.get("original_checkpoint_id") or f"dec10-overnight/{req['id']}/step-000032"
    rows=endpoint["rows"]
    require(endpoint["step"]==32 and endpoint["checkpoint_id"]==identity,"Endpoint names a different checkpoint or update")
    require([p["puzzle_id"] for p in rows]==[p["puzzle_id"] for p in expected],"Endpoint puzzle list differs from the registered panel")
    require(endpoint["evaluation_responses"]==draws*len(expected),"Endpoint has the wrong draw count")
    for metric in ("pass1","pass8"):
        if not all(math.isfinite(r[metric]) and 0<=r[metric]<=1 for r in rows) or not math.isclose(
                endpoint[metric],fmean(r[metric] for r in rows),rel_tol=1e-12,abs_tol=1e-12):
            raise ValueError("Per-puzzle means differ from the endpoint")
    require(all(raw.get(k)==req[k] for k in ("id","seed","rule","rate","candidate_set","action")),
            "Result metadata differs from the registered attempt")
    require(raw.get("checkpoint_id")==identity and raw.get("panel")==label
            and all(raw.get(m)==endpoint[m] for m in ("pass1","pass8")), "Result receipt differs from the durable endpoint")
    if label!="validation":
        name="untouched-panel.json" if label=="fresh-panel" else "original-test.json"
        require(raw["panel_sha256"]==hashlib.sha256((ROOT/"code/replay/reference"/name).read_bytes()).hexdigest(),
                "Scored panel checksum differs")
    if req.get("original_training_attempt"):
        require(raw.get("original_training_attempt")==req["original_training_attempt"],"Validation-only training reference differs")


def classify(attempt,provider,worker,raw,endpoint,log,heartbeat,now):
    req=attempt["request"]
    handle=attempt["handle"]
    states=[r["status"] for r in provider["graph"] if r["handle"]==handle]
    if not states or any(s not in TERMINAL for s in states):
        return None
    if worker and (worker.get("id"),worker.get("handle"))!=(req["id"],handle):
        raise ValueError("Worker receipt belongs to a different call")
    if raw and raw.get("id")!=req["id"]:
        raise ValueError("Result belongs to a different attempt")
    outcome={"id":req["id"],"handle":handle}
    for key in ("started","finished","gpu_seconds"):
        if worker.get(key) is not None:outcome[key]=worker[key]
    if outcome.get("gpu_seconds") is not None and (not math.isfinite(outcome["gpu_seconds"]) or outcome["gpu_seconds"]<0):
        raise ValueError("Invalid worker duration")
    if endpoint and raw and raw.get("status") in ("complete","numerical_failure"):
        try:
            check_endpoint(req,raw,endpoint)
        except (KeyError,ValueError,TypeError) as exc:
            return dict(outcome,status="failed",reason="Endpoint or result verification failed: "+str(exc))
        return dict(outcome,status="numerical_failure" if endpoint["pass1"]==0 else raw["status"],
                    result=raw,reason="Verified the complete stored endpoint after a self-referential provider reply")
    if raw.get("status") in ("failed","numerical_failure") or worker.get("status") in ("failed","numerical_failure","timeout"):
        state=raw.get("status") if raw.get("status") in ("failed","numerical_failure") else worker["status"]
        why=raw.get("failure") or worker.get("reason") or worker.get("error_tail") or log[-1200:]
        if state=="failed" and any(t in why.lower() for t in ("keyboardinterrupt","container was terminated","preempted","worker was lost")):
            state="infrastructure_failure"
        return dict(outcome,status=state,result=raw,reason=why)
    started=datetime.fromisoformat(worker["started"]).timestamp() if worker.get("started") else attempt["submitted"]
    expired=now>=started+req["seconds"]+300
    interrupted=any(word in log.lower() for word in ("keyboardinterrupt","preempted","worker was lost","container was terminated"))
    if not (worker.get("finished") or interrupted or expired or any(s!="SUCCESS" for s in states)):
        return None
    # A terminal duplicate is not proof of a completed training or scoring endpoint.
    if endpoint:
        return dict(outcome,status="failed",reason="A stored endpoint lacks its matching completed result receipt")
    fields={k:raw[k] for k in ("checkpoint_id","updates") if k in raw}
    fields["completed_puzzles_reported"]=heartbeat.get("completed_puzzles")
    reason="Provider returned its own handle after the original worker exited without a complete endpoint"
    if interrupted:reason+="; interruption recorded in the worker log"
    return dict(outcome,status="infrastructure_failure",result=dict(fields,status="infrastructure_failure"),reason=reason)


def resolve(job,handle,reply,call,volume,missing,workspace):
    if Path(job).name!=job or reply.get("id")!=job:
        raise ValueError("Duplicate belongs to another job")
    path=ROOT/"attempts"/(job+".json")
    original=path.read_bytes()
    attempt=json.loads(original)
    req=attempt["request"]
    scoped=attempt.get("recovery_scope") in ("authorized Countdown extension","validation-selected Countdown scores") or req.get("recovery")=="set-b-validation-only"
    if not scoped:
        return {"finished":True,"record":reply}
    if (req["id"],req["kind"],attempt["workspace"],attempt["handle"])!=(job,"replay",workspace,handle):
        raise ValueError("Recovery attempt, workspace or handle mismatch")
    dest=ROOT/"collected"/workspace/"recovery-call-evidence"/job
    if (dest/"decision.json").exists():
        record=json.loads((dest/"decision.json").read_bytes())
        if record["handle"]!=handle:raise ValueError("Archived handle differs")
        return {"finished":True,"record":record}
    graph=[dict(handle=i.function_call_id,input=i.input_id,status=i.status.name,task=i.task_id) for i in call.get_call_graph()]
    provider=dict(returned=reply,graph=graph)
    saved={"original-attempt.json":original,"provider.json":document(provider)}
    def capture(key,name):
        try:
            raw=b"".join(volume.read_file(key))
        except missing:
            return None
        saved[name]=raw
        return raw
    def metadata(key,name):
        raw=capture(key,name)
        return json.loads(raw) if raw is not None else {}
    receipt=f"receipts/{job}/"
    run=f"runs/{job}/"
    worker=metadata(receipt+"worker.json","worker.json")
    raw=metadata(run+"result.json","raw-result.json")
    endpoint=metadata(run+panel(req)[0],"endpoint.json")
    beat=metadata(run+"heartbeat.json","heartbeat.json")
    log=(capture(receipt+"worker.log","worker.log") or b"").decode(errors="replace")
    record=classify(attempt,provider,worker,raw,endpoint,log,beat,time.time())
    if record is None:
        return {"finished":False,"poll_error":"Self-referential provider reply; awaiting durable worker evidence"}
    record["evidence"]=str(dest.relative_to(ROOT)/"decision.json")
    saved["decision.json"]=document(record)
    dest.parent.mkdir(parents=True,exist_ok=True)
    # Expose the entire evidence set atomically; a later poll reuses these exact bytes.
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging=Path(tmp)/"bundle";staging.mkdir()
        for name,content in saved.items():(staging/name).write_bytes(content)
        os.rename(staging,dest)
    return {"finished":True,"record":record}
