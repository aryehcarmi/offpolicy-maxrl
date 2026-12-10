"""Dedicated, bounded A10 invocation for the seven previously interrupted Set B validations."""
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import modal

NAME="maxrl-dec10-exploratory-validation-only"
app=modal.App(NAME,tags={"study":"dec10-overnight-exploratory"})
volume=modal.Volume.from_name("dec10-overnight-exploratory-v1",environment_name="main")
source=modal.Volume.from_name("countdown-maxrl",environment_name="main")
base=Path("/opt/offpolicy-maxrl")
image=None
if modal.is_local():
    here=Path(__file__).resolve().parent
    release=Path((here.parents[3]/"controller/release.path").read_text().strip())
    sys.path.insert(0,str(release))
    from scripts.modal_countdown import build_image
    image=build_image(release).add_local_dir(here.parent/"replay","/opt/dec10/replay",ignore=["__pycache__","*.pyc"]).add_local_file(here/"evaluate.py","/opt/dec10/evaluate.py")

@app.function(image=image,serialized=True,include_source=False,gpu="A10",cpu=(2,2),memory=(16384,16384),
              volumes={"/overnight":volume,"/countdown":source.with_mount_options(read_only=True)},
              retries=0,single_use_containers=True,timeout=3675,scaledown_window=2,min_containers=0,
              buffer_containers=0,max_containers=4)
def run(req):
    start=time.time()
    stamp=lambda: dt.datetime.now(dt.timezone.utc).isoformat()
    if req.get("recovery")!="set-b-validation-only" or not 0<int(req["seconds"])<=3600:
        raise ValueError("Invalid validation recovery request")
    job=req["id"]
    if not all(c.isalnum() or c=="-" for c in job): raise ValueError("Invalid job id")
    audit=Path("/overnight/receipts")/job
    audit.mkdir(parents=True,exist_ok=True)
    request_file=audit/"request.json"
    with request_file.open("x") as f: json.dump(req,f,sort_keys=True)
    record={"id":job,"status":"running","kind":"replay","handle":modal.current_function_call_id(),"started":stamp()}
    def publish():
        (audit/"worker.json").write_text(json.dumps(record,sort_keys=True))
        volume.commit()
    publish()
    env={**os.environ,"PYTHONPATH":"/opt/dec10/replay:/opt/offpolicy-maxrl/src:/opt/offpolicy-maxrl","PYTHONDONTWRITEBYTECODE":"1"}
    try:
        with (audit/"worker.log").open("w",buffering=1) as log:
            proc=subprocess.Popen([str(base/".venv/bin/python"),"/opt/dec10/evaluate.py",str(request_file)],
                                  stdout=log,stderr=subprocess.STDOUT,env=env,cwd=base)
            try:
                while proc.poll() is None and time.time()<start+req["seconds"]:
                    try: proc.wait(timeout=max(.1,min(45,start+req["seconds"]-time.time())))
                    except subprocess.TimeoutExpired: volume.commit()
                if proc.poll() is None:
                    record.update(status="timeout",reason="fixed validation-only timeout")
                else:
                    record.update(status="complete" if proc.returncode==0 else "failed",exit_code=proc.returncode)
            finally:
                if proc.poll() is None: proc.kill();proc.wait()
        result_path=Path("/overnight/runs")/job/"result.json"
        if result_path.exists():
            record["result"]=json.loads(result_path.read_bytes())
            if record["result"]["status"]!="complete":record["status"]=record["result"]["status"]
        elif record["status"]=="complete":
            record.update(status="failed",reason="Missing validation receipt")
        if record["status"]!="complete":
            with (audit/"worker.log").open("rb") as f:
                f.seek(max(0,f.seek(0,2)-1800))
                record["error_tail"]=f.read().decode(errors="replace")
    finally:
        record.update(gpu_seconds=time.time()-start,finished=stamp())
        publish()
    return record

if __name__=="__main__":
    if os.environ.get("MODAL_PROFILE") not in ("acarmi","profile-secondary"): raise SystemExit("Unsupported Modal profile")
    app.deploy(environment_name="main")
