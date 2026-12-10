"""One score per registered bank, seed and panel, following validation selection."""
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

NAME = "maxrl-dec10-exploratory-replay-score-recovery"
app = modal.App(NAME, tags={"study":"dec10-overnight-exploratory"})
native = modal.Volume.from_name("countdown-maxrl", environment_name="main")
output = modal.Volume.from_name("dec10-overnight-exploratory-v1", environment_name="main")
claims = modal.Dict.from_name("dec10-overnight-exploratory-claims", environment_name="main")
BASE = Path("/opt/offpolicy-maxrl")
MAX_SECONDS = 9300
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
    image = image.add_local_file(Path(__file__).with_name("saved_test_batches.py"),"/opt/dec10/replay/saved_test_batches.py")


def validate(request):
    seed=request["seed"]
    bank, action, arm = request["candidate_set"], request["action"], request["rule"]
    if request["kind"] != "replay" or seed not in range(101,106) or action not in ("test","fresh-panel"):
        raise ValueError("Unsupported recovery score")
    if bank=="control":
        expected=(arm=="C" and request["rate"]==1e-6 and request["baseline_arm"]=="C") or (
                  arm=="Fresh" and request["rate"]==9e-6 and request["baseline_arm"]=="F32")
        if action!="fresh-panel" or not expected:
            raise ValueError("Unexpected frozen comparator")
        slot=f"5-countdown-{seed}-control-{arm}-frozen-0-fresh-panel-a1"
    else:
        if bank not in ("A","B") or arm not in ("Count","SNIS","cap2") or request["rate"] not in (1e-6,3e-6,9e-6):
            raise ValueError("Unexpected candidate")
        selection=request["selection"]
        if selection["bank"]!=bank or not selection["grid_terminal"] or selection["parents"].get(str(seed))!=request["training_id"] or len(selection["parents"])!=5:
            raise ValueError("Missing complete five-seed winner binding")
        slot=f"5-countdown-{seed}-{bank}-winner-selected-0-{action}-a1"
    if request.get("retry_of") == slot:
        slot = slot[:-1] + "2"
    if request["id"]!=slot or (action=="fresh-panel" and not request["qualified_banks"]):
        raise ValueError("Unregistered score slot or no primary criterion passed")
    if len(request["checkpoint_manifest_sha256"])!=64 or not request["checkpoint_id"]:
        raise ValueError("Missing pinned source weights")


@app.function(image=image,serialized=True,include_source=False,gpu="A10",cpu=(2,2),memory=(16384,16384),
              volumes={"/countdown":native.with_mount_options(read_only=True),"/overnight":output},
              retries=0,scaledown_window=2,single_use_containers=True,timeout=9390,
              env={"DEC10_RECOVERY_WORKSPACE":lane},min_containers=0,buffer_containers=0,max_containers=8)
def run(request):
    started=time.time()
    stamp=lambda: dt.datetime.now(dt.timezone.utc).isoformat()
    account=os.environ["DEC10_RECOVERY_WORKSPACE"]
    job=request["id"]
    validate(request)
    if account != request["scoring_workspace"]:
        raise ValueError("Score was reserved in another workspace")
    seconds=request["seconds"]
    if type(seconds) is not int or not 1 <= seconds <= MAX_SECONDS:
        raise ValueError("Score exceeds finite 9300-second bound")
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
    claims.hydrate()
    output.hydrate()
    app.deploy(environment_name="main")
