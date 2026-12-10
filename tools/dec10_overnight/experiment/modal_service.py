"""Isolated exploratory worker. The original study volume is mounted read-only."""
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

KIND = os.environ.get("DEC10_KIND", "sorting")
if KIND not in ("sorting", "banks", "replay"):
    raise ValueError(KIND)
NAME = "maxrl-dec10-exploratory-" + ("sort-confirm" if KIND=="sorting" and os.getenv("DEC10_CONFIRM")=="1" else KIND)
app = modal.App(NAME, tags={"study": "dec10-overnight-exploratory"})
old = modal.Volume.from_name("countdown-maxrl", environment_name="main")
out = modal.Volume.from_name("dec10-overnight-exploratory-v1", create_if_missing=True, environment_name="main")
claims = modal.Dict.from_name("dec10-overnight-exploratory-claims",create_if_missing=True,environment_name="main")
REMOTE = Path("/opt/offpolicy-maxrl")
image = None
if modal.is_local():
    code = Path(__file__).resolve().parent
    release = Path((code.parents[2]/"controller/release.path").read_text().strip())
    sys.path.insert(0, str(release))
    from scripts.modal_countdown import build_image
    image = build_image(release).add_local_dir(code/KIND, "/opt/dec10/"+KIND, ignore=["__pycache__", "*.pyc"])

@app.function(image=image,serialized=True,include_source=False,gpu="A10",cpu=(2,2),memory=(16384,16384),
              volumes={"/countdown":old.with_mount_options(read_only=True),"/overnight":out},
              retries=0,scaledown_window=2,single_use_containers=True,timeout=10800,
              env={"DEC10_KIND":KIND},min_containers=0,buffer_containers=0,max_containers=10)
def run(request):
    started=time.time()
    stamp=lambda: dt.datetime.now(dt.timezone.utc).isoformat()
    cutoff=dt.datetime.fromisoformat("2026-12-10T04:30:00-05:00").timestamp()
    deadline=dt.datetime.fromisoformat("2026-12-10T07:00:00-05:00").timestamp()
    kind=request["kind"]
    job=request["id"]
    if not job or any(x not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for x in job):
        raise ValueError("invalid job ID")
    if kind!=os.environ["DEC10_KIND"]:
        raise ValueError("wrong worker kind")
    claim=(job,modal.current_function_call_id())
    if not claims.put(job, claim, skip_if_exists=True):
        return {"status":"duplicate","original_handle":claims[job][1],"id":job}
    audit=Path("/overnight/receipts")/job
    audit.mkdir(parents=True, exist_ok=True)
    payload_path=audit/"request.json"
    payload_path.write_text(json.dumps(request,sort_keys=True))
    record={"id":job,"started":stamp(),"kind":kind,"status":"running","handle":claim[1]}
    def publish():
        (audit/"worker.json").write_text(json.dumps(record,sort_keys=True))
        out.commit()
    publish()
    runtime=min(int(request["seconds"]),int(deadline-time.time()-90))
    local_result=Path("/overnight/runs")/job/"result.json"
    if time.time()>=cutoff or runtime<=0:
        record.update(status="skipped_deadline",finished=stamp(),gpu_seconds=time.time()-started)
        publish()
        return record
    python=str(REMOTE/".venv/bin/python")
    directory=Path("/opt/dec10")/kind
    if kind=="sorting":
        entry="confirm_sort.py" if request["action"]=="confirm" else "sort_worker.py"
        cmd=[python,str(directory/entry),"--request",str(payload_path),"--out",str(local_result.parent)]
    elif kind=="banks":
        cmd=[python,str(directory/"generate.py"),"--seed",str(request["seed"]),"--shard",str(request["shard"]),
             "--source-root","/countdown","--output-root","/overnight"]
    else:
        cmd=[python,str(directory/"worker.py"),"--request",str(payload_path),"--source-root","/countdown","--output-root","/overnight"]
    env={**os.environ,"PYTHONPATH":str(REMOTE)+":"+str(REMOTE/"src")+":"+str(directory.parent),"PYTHONDONTWRITEBYTECODE":"1"}
    proc=None
    try:
        with (audit/"worker.log").open("w",buffering=1) as log:
            proc=subprocess.Popen(cmd,cwd=REMOTE,stdout=log,stderr=subprocess.STDOUT,env=env)
            until=min(started+runtime,deadline-75)
            while time.time()<until and proc.poll() is None:
                try:
                    proc.wait(timeout=max(.1,min(45,until-time.time())))
                except subprocess.TimeoutExpired:
                    out.commit()
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
                record.update(status="timeout",reason="fixed wall-clock limit")
            else:
                record.update(status="complete" if proc.returncode==0 else "failed",exit_code=proc.returncode)
            if local_result.is_file():
                result=json.loads(local_result.read_bytes())
                if result.get("status") in ("numerical_failure","failed","infrastructure_failure"):
                    record["status"]=result["status"]
                record["result"]=result
            elif kind!="banks" and record["status"]=="complete":
                record.update(status="failed",reason="missing result.json")
            if record["status"]!="complete":
                with (audit/"worker.log").open("rb") as f:
                    f.seek(max(0,f.seek(0,2)-2400))
                    record["error_tail"]=f.read().decode(errors="replace")
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        record.update(finished=stamp(),gpu_seconds=time.time()-started)
        publish()
    return record

if __name__=="__main__":
    if os.environ.get("MODAL_PROFILE") not in ("acarmi","profile-secondary"):
        raise SystemExit("unexpected profile")
    claims.hydrate()
    out.hydrate()
    app.deploy(environment_name="main")

