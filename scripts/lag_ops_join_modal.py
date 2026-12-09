"""Deploy the frozen training worker and measure concurrent A10s on its image."""
import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

from scripts import modal_countdown as matrix
app = modal.App("maxrl-lag-slot-check", tags={"study":"lag-window-v1"})
claims = modal.Dict.from_name("maxrl-lag-slot-check", create_if_missing=True)
volume = modal.Volume.from_name(matrix.VOLUME_NAME)
release = Path(os.environ.get("LAG_WORKER_RELEASE", matrix.REMOTE_REPO))
image = matrix.build_image(release) if modal.is_local() else None


@app.function(image=image, serialized=True, gpu="A10", cpu=(2, 2), memory=(16384, 16384), volumes={"/countdown": volume},
              timeout=150, retries=0, scaledown_window=2, single_use_containers=True)
def slot_check(batch, index, count, expected):
    # Use the exact training interpreter and the same files served to worker().
    program = ("from pathlib import Path;from maxrl.lag_ops_worker import code_hash; "
               "print(code_hash(Path('/opt/offpolicy-maxrl')))")
    actual = subprocess.check_output([str(matrix.REMOTE_REPO/".venv/bin/python"), "-c", program], text=True).strip()
    if actual != expected:
        raise ValueError("Deployed integration digest differs from the controller")
    device = subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid","--format=csv,noheader"],
                                     text=True).strip()
    if "A10" not in device or "\n" in device or "GPU-" not in device:
        raise RuntimeError(f"Unexpected allocated accelerator {device}")
    start = time.time()
    claims.put((batch,index),True)
    # Exit together if all slots fit. A wall-clock cap also measures smaller workspaces.
    while time.time() - start < 60 and not all(claims.get((batch,i),False) for i in range(count)):
        time.sleep(2)
    time.sleep(1)
    return {"device":device,"start":start,"end":time.time(),"code_sha256":actual}


def peak(rows):
    return max((len({r["device"] for r in rows if r["start"] <= at < r["end"]})
                for at in (r["start"] for r in rows)), default=0)


def probe(slots, expected):
    from concurrent.futures import ThreadPoolExecutor
    active = []
    batch = "capacity-" + uuid.uuid4().hex
    fn = slot_check
    worker = modal.Function.from_name("maxrl-lag-window-v1", "worker")
    worker.hydrate()
    try:
        for i in range(slots):
            active.append(fn.spawn(batch,i,slots,expected))
        def receive(call):
            try:
                return call.get(timeout=145)
            except TimeoutError:
                return None
        with ThreadPoolExecutor(max_workers=slots) as pool:
            rows = [r for r in pool.map(receive,active) if r is not None]
    finally:
        for call in active:
            call.cancel(terminate_containers=True)
        for i in range(slots):
            claims.pop((batch,i),None)
    return {"slots":peak(rows),"allocations":rows,"worker_id":worker.object_id}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","probe"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--slots",type=int,required=True)
    p.add_argument("--code",required=True)
    p.add_argument("--inputs",type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        from scripts.lag_ops_relay import ModalVolume, sha
        record=json.loads(args.inputs.read_bytes())
        import os
        profile = os.environ["MODAL_PROFILE"]
        vol = modal.Volume.from_name(matrix.VOLUME_NAME, create_if_missing=True)
        vol.hydrate()
        target = ModalVolume({"volume":matrix.VOLUME_NAME,"profile":profile,"prefix":"lag-window-v1"})
        for key, spec in record.items():
            path=Path(spec["path"])
            if sha(path)!=spec["sha256"]:
                raise ValueError("Local staged panel digest mismatch")
            target.upload(key,path,spec["sha256"])
        result={"volume":matrix.VOLUME_NAME,"inputs":{k:v["sha256"] for k,v in record.items()}}
    else:
        with app.run():
            result=probe(args.slots,args.code)
    from scripts.lag_ops_relay import write_once, canonical
    write_once(args.out,canonical(result))


if __name__=="__main__":
    main()
