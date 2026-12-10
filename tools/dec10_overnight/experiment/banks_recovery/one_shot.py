"""One ephemeral Modal input; read both prior volumes, write only new five-batch volume."""
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
NAME="maxrl-dec10-five-batches-104"
JOB="extension-b104-shard0-a2"
app=modal.App(NAME,tags={"study":"dec10-overnight-exploratory"})
src=modal.Volume.from_name("countdown-maxrl",environment_name="main")
old=modal.Volume.from_name("dec10-overnight-exploratory-v1",environment_name="main")
private=modal.Volume.from_name("dec10-b104-private-recovery-v1",environment_name="main",create_if_missing=True)
image=None
if modal.is_local():
    rel=Path((ROOT.parents[1]/"controller/release.path").read_text().strip())
    sys.path.insert(0,str(rel))
    from scripts.modal_countdown import build_image
    image=build_image(rel).add_local_dir(HERE.parent/"banks","/opt/banks",ignore=["__pycache__","*.pyc"])
    for filename in ("only_five.py","manifest.json"):
        image=image.add_local_file(HERE/filename,"/opt/recovery/"+filename)


@app.function(image=image,serialized=True,include_source=False,gpu="A10",cpu=(2,2),memory=(16384,16384),
              volumes={"/countdown":src.with_mount_options(read_only=True),
                       "/previous":old.with_mount_options(read_only=True),"/private_out":private},
              retries=0,timeout=4500,max_containers=1,single_use_containers=True,scaledown_window=2)
def generate_five():
    begin=time.time()
    base=Path("/private_out")
    handle=modal.current_function_call_id()
    with (base/"attempt-started.json").open("x") as f:
        json.dump(dict(id=JOB,handle=handle,started=begin),f)
    private.commit()
    receipt=dict(id=JOB,handle=handle,status="running")
    proc=None
    try:
        with (base/"worker.log").open("w") as f:
            env={**os.environ,"PYTHONPATH":"/opt/offpolicy-maxrl/src:/opt/banks","PYTHONDONTWRITEBYTECODE":"1"}
            proc=subprocess.Popen(["/opt/offpolicy-maxrl/.venv/bin/python","/opt/recovery/only_five.py"],
                                  cwd="/opt/offpolicy-maxrl",stdout=f,stderr=subprocess.STDOUT,env=env)
            until=begin+4350
            while proc.poll() is None and time.time()<until:
                try:proc.wait(timeout=max(.05,min(30,until-time.time())))
                except subprocess.TimeoutExpired: private.commit()
        if proc.poll() is None:
            proc.kill();proc.wait(timeout=10);receipt["status"]="timeout"
        elif proc.returncode or not (base/"five-batches.json").is_file():
            receipt.update(status="failed",exit_code=proc.returncode)
        else:
            receipt.update(status="complete",generated_responses=1280)
    except BaseException as exc:
        receipt.update(status="interrupted",error=type(exc).__name__+": "+str(exc))
    finally:
        if proc and proc.poll() is None:proc.kill()
        receipt.update(started_unix=begin,finished_unix=time.time(),gpu_seconds=time.time()-begin)
        (base/"receipt.json").write_text(json.dumps(receipt,sort_keys=True)+"\n")
        private.commit()
    return receipt


if __name__=="__main__":
    if os.environ.get("MODAL_PROFILE")!="profile-secondary" or modal.Workspace.from_context().hydrate().name!="aryehcarmi":
        raise ValueError("Wrong scope")
    sys.path.insert(0,str(HERE.parent))
    import operations
    m=json.loads((HERE/"manifest.json").read_bytes())
    assert m["global_steps"]==list(range(100,105)) and m["workspace"]=="aryehcarmi"
    dest=ROOT/"extension"/JOB
    with operations.guard():
        costs=json.loads((ROOT/"report/costs.json").read_bytes())["aryehcarmi"]
        used=max(float(costs["provider_reported_usd"]),float(costs["terminal_estimated_usd"]))
        reserved=costs["active_reserved_usd"]
        if used+reserved+3>50 or m["reservation_usd"]>3:raise ValueError("Cost bound exceeded")
        with (dest/"reservation.json").open("x") as f:
            json.dump(dict(id=JOB,workspace=m["workspace"],reserved_usd=m["reservation_usd"],
                           max_allocated_usd=3,base_estimate=used,base_reserved=reserved,
                           recorded_at=dt.datetime.now(dt.timezone.utc).isoformat()),f)
    with app.run(detach=True,environment_name="main"):
        call=generate_five.spawn()
        with (dest/"handle.json").open("x") as f:json.dump(dict(id=JOB,handle=call.object_id),f)
        print(JOB,call.object_id,flush=True)
        result=call.get(timeout=4800)
        (dest/"provider-result.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
        print(result,flush=True)
