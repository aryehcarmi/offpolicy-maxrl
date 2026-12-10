"""One-shot, finite recovery for eight Set A calls or seven seed-104 Set B calls."""
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

NAME = "maxrl-dec10-exploratory-replay-recovery"
app = modal.App(NAME, tags={"study":"dec10-overnight-exploratory"})
native = modal.Volume.from_name("countdown-maxrl", environment_name="main")
output = modal.Volume.from_name("dec10-overnight-exploratory-v1", environment_name="main")
claims = modal.Dict.from_name("dec10-overnight-exploratory-claims", environment_name="main")
BASE = Path("/opt/offpolicy-maxrl")
CPU_SECONDS = 3900
ORIGINAL = "5-countdown-{seed}-{bank}-{rule}-{rate}-0-train-a{attempt}"
image = None
lane = os.environ.get("DEC10_RECOVERY_WORKSPACE","")
if modal.is_local():
    lane = {"acarmi":"acarmi","profile-secondary":"aryehcarmi"}[os.environ["MODAL_PROFILE"]]
    code = Path(__file__).resolve().parent.parent
    release = Path((code.parents[2]/"controller/release.path").read_text().strip())
    sys.path.insert(0,str(release))
    from scripts.modal_countdown import build_image
    image = build_image(release).add_local_dir(code/"replay/reference", "/opt/dec10/replay/reference")
    image = image.add_local_file(Path(__file__).with_name("worker.py"),"/opt/dec10/replay/worker.py")


def expected_slots(workspace):
    if workspace == "acarmi":
        configs=[(seed,"A",rule,rate,2) for seed in (101,102) for rule in ("SNIS","cap2") for rate in ("3e-6","9e-6")]
    elif workspace == "aryehcarmi":
        configs=[(104,"B",rule,rate,1) for rule in ("SNIS","cap2") for rate in ("3e-6","9e-6")]
        configs += [(104,"B","Count",rate,1) for rate in ("1e-6","3e-6","9e-6")]
    else:
        raise ValueError("Unexpected recovery workspace")
    return {ORIGINAL.format(seed=s,bank=b,rule=m,rate=r,attempt=a):(s,b,m,float(r)) for s,b,m,r,a in configs}


@app.function(image=image,serialized=True,include_source=False,gpu="A10",cpu=(2,2),memory=(16384,16384),
              volumes={"/countdown":native.with_mount_options(read_only=True),"/overnight":output},
              retries=0,scaledown_window=2,single_use_containers=True,timeout=3990,
              env={"DEC10_RECOVERY_WORKSPACE":lane},min_containers=0,buffer_containers=0,max_containers=8)
def run(request):
    started=time.time()
    stamp=lambda: dt.datetime.now(dt.timezone.utc).isoformat()
    account=os.environ["DEC10_RECOVERY_WORKSPACE"]
    job=request["id"]
    if (request["kind"],request["action"]) != ("replay","train") or expected_slots(account).get(job) != (
            request.get("seed"),request.get("candidate_set"),request.get("rule"),request.get("rate")):
        raise ValueError("Request is not one of this lane's enumerated recovery jobs")
    seconds=request["seconds"]
    if type(seconds) is not int or not 1 <= seconds <= CPU_SECONDS:
        raise ValueError("Admission exceeds this job's 3900-second limit")
    call_id=modal.current_function_call_id()
    if not claims.put(job,(job,call_id),skip_if_exists=True):
        return {"status":"duplicate","original_handle":claims[job][1],"id":job}
    audit=Path("/overnight/receipts")/job
    audit.mkdir(parents=True,exist_ok=True)
    req=audit/"request.json"
    req.write_text(json.dumps(request,sort_keys=True))
    record={"id":job,"started":stamp(),"kind":"replay","status":"running","handle":call_id}
    def commit():
        (audit/"worker.json").write_text(json.dumps(record,sort_keys=True))
        output.commit()
    commit()
    cmd=[str(BASE/".venv/bin/python"),"/opt/dec10/replay/worker.py","--request",str(req),
         "--source-root","/countdown","--output-root","/overnight"]
    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","PYTHONPATH":str(BASE)+":"+str(BASE/"src")}
    proc=None
    try:
        with (audit/"worker.log").open("w",buffering=1) as log:
            proc=subprocess.Popen(cmd,cwd=BASE,env=env,stdout=log,stderr=subprocess.STDOUT)
            until=started+seconds
            while time.time()<until and proc.poll() is None:
                try:
                    proc.wait(timeout=max(.1,min(45,until-time.time())))
                except subprocess.TimeoutExpired:
                    output.commit()
            if proc.poll() is None:
                proc.kill();proc.wait(timeout=10)
                record.update(status="timeout",reason="reserved recovery wall-clock limit")
            else:
                record.update(status="complete" if proc.returncode==0 else "failed",exit_code=proc.returncode)
            result=Path("/overnight/runs")/job/"result.json"
            if result.exists():
                item=json.loads(result.read_bytes())
                record["result"]=item
                if item["status"]!="complete":record["status"]=item["status"]
            elif record["status"]=="complete":
                record.update(status="failed",reason="missing result")
            if record["status"]!="complete":
                with (audit/"worker.log").open("rb") as stream:
                    stream.seek(max(0,stream.seek(0,2)-2400))
                    record["error_tail"]=stream.read().decode(errors="replace")
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        record.update(finished=stamp(),gpu_seconds=time.time()-started)
        commit()
    return record


if __name__=="__main__":
    if modal.Workspace.from_context().hydrate().name!=lane:
        raise RuntimeError("Profile does not match destination")
    assert len(expected_slots(lane))=={"acarmi":8,"aryehcarmi":7}[lane]
    claims.hydrate()
    output.hydrate()
    app.deploy(environment_name="main")
