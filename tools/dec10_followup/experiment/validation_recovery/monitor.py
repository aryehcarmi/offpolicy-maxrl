"""Watch only recorded Set B recovery handles and verify their validation exports when finished."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import modal
from dispatch import CODE, op
sys.path.insert(0,str(CODE/"replay"))
from collect import save, store_bytes


def await_call(a):
    call=modal.FunctionCall.from_id(a["handle"])
    while True:
        try:
            return call.get(timeout=45)
        except TimeoutError as exc:
            if isinstance(exc,modal.exception.FunctionTimeoutError):
                return dict(id=a["request"]["id"],status="timeout",reason="Provider timeout")
        except (modal.exception.RemoteError, modal.exception.ExecutionError) as exc:
            return dict(id=a["request"]["id"],status="provider_failure",reason=str(exc))
        except (modal.exception.ConnectionError, modal.exception.ResourceExhaustedError):
            time.sleep(20)


def verify_download(volume,a,record):
    rq=a["request"]; ident=rq["id"]; chk=rq["original_checkpoint_id"]
    local=op.ROOT/"collected"/a["workspace"]
    def get(name):
        p=local/name;h=store_bytes(p,volume.read_file(name))
        return p,h
    out=f"runs/{ident}";audit=f"receipts/{ident}"
    for n in ("worker.json","request.json"):
        get(f"{audit}/{n}")
    rp,_=get(f"{out}/result.json")
    r=json.loads(rp.read_bytes())
    if record["result"]!=r or r["checkpoint_id"]!=chk or r["new_training_updates"]!=0:
        raise ValueError("Recovery receipt or original checkpoint identity differs")
    ep,h=get(f"{out}/validation/000032.json")
    e=json.loads(ep.read_bytes())
    hashes,sha=get(f"{out}/checkpoint-sha256.json")
    if sha!=rq["recorded_checkpoint_manifest_sha256"] or h!=r["validation_sha256"] or e["step"]!=32 or e["checkpoint_id"]!=chk:
        raise ValueError("Output or checkpoint hashes mismatch")
    if len(e["rows"])!=128 or len({row["puzzle_id"] for row in e["rows"]})!=128:
        raise ValueError("Validation panel must contain 128 unique puzzles")
    for i in range(0,128,8):
        rel=f"validation/000032-draws/{i:06}.jsonl"
        path,sha=get(f"{out}/{rel}")
        if rel in rq["validation_draw_files"] and sha!=rq["validation_draw_files"][rel]:
            raise ValueError("A reused draw chunk differs from the original hash")
        with path.open() as f: draws=[json.loads(line) for line in f]
        if len(draws)!=64:raise ValueError("Wrong chunk draw count")
        for j in range(8):
            rows=draws[j*8:(j+1)*8];ev=e["rows"][i+j]
            if any(d["checkpoint_id"]!=chk or d["puzzle_id"]!=ev["puzzle_id"] for d in rows):
                raise ValueError("A validation response belongs to a different checkpoint or puzzle")
            hits=sum(d["reward"] for d in rows)
            if ev["pass1"]!=hits/8 or ev["pass8"]!=float(hits>0):
                raise ValueError("Per-puzzle accuracy does not reproduce")
    for key in ("pass1","pass8"):
        if e[key]!=r[key] or not math.isclose(e[key],sum(row[key] for row in e["rows"])/128,abs_tol=1e-12):
            raise ValueError("Endpoint does not reproduce from puzzle-level results")
    if r["evaluation_responses_total"]!=1024 or r["generated_responses"]+8*rq["completed_validation_puzzles"]!=1024:
        raise ValueError("New and reused response counts do not sum to 1024")
    save(local/out/"recovery-verification.json",dict(job=ident,original_checkpoint_id=chk,verified=True,
         checkpoint_manifest_sha256=rq["recorded_checkpoint_manifest_sha256"],draws=1024,
         reused_draws=8*rq["completed_validation_puzzles"],new_draws=r["generated_responses"],
         validation_sha256=h,pass1=e["pass1"],pass8=e["pass8"]))


def main(ws):
    if os.environ["MODAL_PROFILE"]!=op.PROFILE[ws] or modal.Workspace.from_context().hydrate().name!=ws:
        raise ValueError("Wrong authorized workspace")
    volume=modal.Volume.from_name("dec10-overnight-exploratory-v1",environment_name="main")
    selected=[a for a in op.journal().values() if a["workspace"]==ws and a["request"].get("recovery")=="set-b-validation-only" and a.get("handle")]
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        futures={pool.submit(await_call,a):a for a in selected}
        for f in as_completed(futures):
            a=futures[f];rq=a["request"]; r=f.result()
            if r.get("id")!=rq["id"]:raise ValueError("Call returned a foreign attempt ID")
            status=r["status"]
            if status=="complete":
                try:
                    verify_download(volume,a,r)
                except Exception as exc:
                    status="verification_error"
                    r=dict(r,reason=f"{type(exc).__name__}: {exc}")
            else:
                for remote in (f"receipts/{rq['id']}/worker.log",f"receipts/{rq['id']}/worker.json"):
                    try:store_bytes(op.ROOT/"collected"/ws/remote,volume.read_file(remote))
                    except (FileNotFoundError,modal.exception.NotFoundError):pass
            with op.guard():
                path=op.ATT/(rq["id"]+".json")
                live=json.loads(path.read_bytes())
                if live["handle"]!=a["handle"]:raise ValueError("Attempt handle changed")
                seconds=r.get("gpu_seconds")
                cost=min(a["reserved_usd"],(seconds+85)*op.RESERVE_RATE/3600) if seconds is not None else a["reserved_usd"]
                live.update(state=status,record=r,estimated_usd=cost,finished=time.time(),reason=r.get("reason",r.get("error_tail","")))
                op.atomic(path,live)
            op.export()
            print(rq["id"],status,round(cost,4),str(r.get("reason",r.get("error_tail","")))[-400:],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("workspace",choices=op.CAP);main(p.parse_args().workspace)
