"""Reconcile eight self-referential duplicate replies against archived provider and worker evidence."""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))
import operations as ops

SLOTS = {
    "acarmi": [
        "5-countdown-102-B-SNIS-3e-6-0-train-a1",
        "5-countdown-102-B-Count-1e-6-0-train-a1",
        "5-countdown-105-B-Count-3e-6-0-train-a1"],
    "aryehcarmi": [
        "2-countdown-104-B-sampler96-0-generate-s0-a1",
        "5-countdown-103-B-Count-1e-6-0-train-a1",
        "5-countdown-103-B-Count-3e-6-0-train-a1",
        "5-countdown-103-B-Count-9e-6-0-train-a1",
        "5-countdown-103-B-SNIS-9e-6-0-train-a1"],
}

def digest(data):
    return hashlib.sha256(data).hexdigest()


def frozen(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file():
        if path.read_bytes() != content:
            raise ValueError(f"Conflicting immutable evidence: {path}")
    else:
        with path.open("xb") as file:
            file.write(content)


def document(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def collect(workspace):
    import modal
    if os.environ.get("MODAL_PROFILE") != ops.PROFILE[workspace] or modal.Workspace.from_context().hydrate().name!=workspace:
        raise ValueError("Workspace mismatch")
    vol=modal.Volume.from_name("dec10-overnight-exploratory-v1",environment_name="main")
    panel=ROOT.parents[2]/"offpolicy-maxrl/data/validation.jsonl"
    ids=[json.loads(line)["puzzle_id"] for line in panel.read_bytes().splitlines()]
    assert len(ids)==128

    def check(job):
        attempt_file=ops.ATT/(job+".json")
        attempt=json.loads(attempt_file.read_bytes())
        handle=attempt["handle"]
        assert attempt["workspace"]==workspace and attempt["request"]["id"]==job
        dest=ROOT/"host/interrupted-call-evidence"/job
        if (dest/"diagnostic.json").exists():
            return json.loads((dest/"diagnostic.json").read_bytes())
        original=attempt_file.read_bytes()
        assert attempt["state"]=="submitted"
        call=modal.FunctionCall.from_id(handle)
        duplicate=call.get(timeout=0)
        graph=call.get_call_graph()
        parts=[dict(handle=i.function_call_id,input=i.input_id,status=i.status.name,task=i.task_id) for i in graph]
        assert duplicate["status"]=="duplicate" and duplicate["original_handle"]==handle
        assert any(i["handle"]==handle and i["status"]=="SUCCESS" for i in parts)
        def get(key): return b"".join(vol.read_file(key))
        wr=get(f"receipts/{job}/worker.json")
        ww=json.loads(wr)
        assert ww["id"]==job and ww["handle"]==handle and "finished" in ww
        log=get(f"receipts/{job}/worker.log")
        assert b"KeyboardInterrupt" in log
        frozen(dest/"original-attempt.json",original)
        frozen(dest/"worker.json",wr)
        frozen(dest/"worker.log",log)
        frozen(dest/"provider.json",document(dict(returned=duplicate, graph=parts)))
        rec=dict(job=job,workspace=workspace,handle=handle,production_call=duplicate["original_handle"],
                 started=ww["started"], finished=ww["finished"],gpu_seconds=ww["gpu_seconds"],
                 remote_worker_sha256=digest(wr), log_sha256=digest(log), provider=parts,
                 no_validated_endpoint=True)
        if attempt["request"]["kind"]=="banks":
            listing={s.path.strip("/"):s.size for s in vol.listdir("banks/B/104",recursive=True)}
            assert "banks/B/104/shard-0.json" not in listing
            base="banks/B/104/candidates"
            saved=[i for i in range(97,105) if all(f"{base}/step-{i:06d}/{n}" in listing for n in ("rows.jsonl","bank.json"))]
            assert saved==[97,98,99]
            rec.update(completed_global_steps=saved,durable_generated_responses=256*len(saved),
                       reason="Generation interrupted with KeyboardInterrupt; 3 of 8 shard batches saved. No shard completion receipt.")
        else:
            prefix=f"runs/{job}/"
            files={s.path.strip("/")[len(prefix):]:s.size for s in vol.listdir(prefix.rstrip("/"),recursive=True)}
            result_raw=get(prefix+"result.json")
            res=json.loads(result_raw)
            assert res["id"]==job and res["updates"]==32 and not {"pass1","pass8"}.intersection(res)
            expected_id=res["checkpoint_id"]
            marker=get(prefix+"checkpoint/maxrl_checkpoint.json")
            hashes=get(prefix+"checkpoint-sha256.json")
            if json.loads(marker)["checkpoint_id"]!=expected_id or digest(marker)!=json.loads(hashes)["maxrl_checkpoint.json"]:
                raise ValueError("Mismatched checkpoint marker")
            weights=json.loads(hashes)["model.safetensors"]
            assert len(weights)==64 and files["checkpoint/model.safetensors"]==2384234968
            assert "validation/000032.json" not in files
            chunkprefix="validation/000032-draws/"
            chunks={}
            for n in sorted(k for k in files if k.startswith(chunkprefix) and k.endswith(".jsonl")):
                start=int(Path(n).stem)
                raw=get(prefix+n)
                rows=[json.loads(line) for line in raw.splitlines()]
                assert len(rows)==64 and [r["puzzle_id"] for r in rows]==[pid for pid in ids[start:start+8] for _ in range(8)]
                assert all(r["checkpoint_id"]==expected_id for r in rows)
                assert len({r["sample_id"] for r in rows})==64
                chunks[n]=digest(raw)
            assert 0<len(chunks)<16
            frozen(dest/"raw-result.json",result_raw)
            frozen(dest/"checkpoint-sha256.json",hashes)
            frozen(dest/"maxrl_checkpoint.json",marker)
            rec.update(updates=32,checkpoint_id=expected_id,weight_bytes=files["checkpoint/model.safetensors"],
                       recorded_weight_sha256=weights,validation_draw_files=chunks,
                       completed_validation_puzzles=8*len(chunks),durable_generated_responses=64*len(chunks),
                       reason=f"Interrupted during validation with KeyboardInterrupt after {8*len(chunks)}/128 puzzles. "
                              "The checkpoint exists; no final validation endpoint was published.")
        frozen(dest/"diagnostic.json",document(rec))
        print("verified",job,rec["durable_generated_responses"],flush=True)
        return rec
    with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(check,SLOTS[workspace]))


def apply():
    docs={job:ROOT/"host/interrupted-call-evidence"/job/"diagnostic.json" for names in SLOTS.values() for job in names}
    records={j:json.loads(path.read_bytes()) for j,path in docs.items()}
    with ops.guard():
        journal=ops.journal()
        for job,ev in records.items():
            a=journal[job]
            assert a["handle"]==ev["handle"] and a["request"]["id"]==ev["job"] and ev["no_validated_endpoint"]
            if a["state"]=="infrastructure_failure" and a.get("record",{}).get("evidence")==str(docs[job].relative_to(ROOT)):
                continue
            if a["state"]!="submitted": raise ValueError(f"Unexpected existing status for {job}: {a['state']}")
            rec=dict(id=job,status="infrastructure_failure",reason=ev["reason"],started=ev["started"],finished=ev["finished"],
                     gpu_seconds=ev["gpu_seconds"], evidence=str(docs[job].relative_to(ROOT)),
                     result=dict(status="infrastructure_failure", generated_responses=ev["durable_generated_responses"],
                                 **{k:ev[k] for k in ("checkpoint_id","updates","completed_validation_puzzles","completed_global_steps") if k in ev}))
            estimate=min(a["reserved_usd"],(rec["gpu_seconds"]+85)*ops.RESERVE_RATE/3600)
            a.update(record=rec,state="infrastructure_failure",reason=ev["reason"],estimated_usd=estimate,
                     finished=datetime.fromisoformat(ev["finished"]).timestamp())
            ops.atomic(ops.ATT/(job+".json"),a)
    ops.export()
    print("Eight uniquely verified interrupted attempts reconciled.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=(*SLOTS,"apply"))
    mode=p.parse_args().mode
    apply() if mode=="apply" else collect(mode)
