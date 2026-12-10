"""Read, bind and optionally mirror one eligible Countdown policy between the two project volumes."""
import argparse
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import modal

VOLUME="dec10-overnight-exploratory-v1"
PROFILE={"acarmi":"acarmi","aryehcarmi":"profile-secondary"}


def bytes_at(volume, path):
    return b"".join(volume.read_file(str(path)))


def write_from(volume, key, destination, expected):
    digest=hashlib.sha256()
    with destination.open("wb") as f:
        for chunk in volume.read_file(str(key)):
            f.write(chunk)
            digest.update(chunk)
    if digest.hexdigest()!=expected:
        raise ValueError(f"Model transfer source SHA-256 mismatch for {key.name}")


def source_record(q, source, native):
    ident=q["checkpoint_id"]; seed=q["seed"]
    if q.get("baseline_arm"):
        name=f"cd-{seed}-{q['baseline_arm']}"
        path=Path("lag-window-v1/jobs")/name/"steps/000032"
        choices=((source,Path("inputs")/path),(native,path))
        for volume, parent in choices:
            try:
                hashes=bytes_at(volume,parent/"checkpoint-sha256.json")
            except (FileNotFoundError,modal.exception.NotFoundError):
                continue
            break
        else:raise FileNotFoundError(f"Cannot find original control weights for {name}")
        result=None
    else:
        name=q["training_id"]
        if Path(name).name!=name or Path(q["policy_attempt"]).name!=q["policy_attempt"]:
            raise ValueError("Invalid training parent")
        parent=Path("runs")/name
        volume=source
        result=bytes_at(volume,parent/"result.json")
        trained=json.loads(result)
        if trained["status"]!="complete" or tuple(trained[k] for k in ("seed","rule","rate","candidate_set","checkpoint_id"))!=tuple(q[k] for k in ("seed","rule","rate","candidate_set","checkpoint_id")):
            raise ValueError("Validation result does not match the selected policy")
        if trained.get("original_training_attempt",name)!=q["policy_attempt"]:
            raise ValueError("Validation parent checkpoint differs")
        try:
            hashes=bytes_at(volume,parent/"checkpoint-sha256.json")
        except (FileNotFoundError,modal.exception.NotFoundError):
            parent=Path("runs")/q["policy_attempt"]
            hashes=bytes_at(volume,parent/"checkpoint-sha256.json")
    marker=json.loads(bytes_at(volume,parent/"checkpoint/maxrl_checkpoint.json"))
    if marker.get("checkpoint_id")!=ident:
        raise ValueError("Checkpoint marker differs")
    h=json.loads(hashes)
    if "model.safetensors" not in h or any(Path(n).name!=n or len(v)!=64 for n,v in h.items()):
        raise ValueError("Unexpected checkpoint contents")
    return name,volume,parent,hashes,result


def run(mode, q, directory):
    account=next(a for a,p in PROFILE.items() if p==os.environ["MODAL_PROFILE"])
    if modal.Workspace.from_context().hydrate().name!=account:
        raise ValueError("Unexpected Modal workspace")
    out=modal.Volume.from_name(VOLUME,environment_name="main")
    if mode=="put":
        rec=json.loads((directory/"mirror.json").read_bytes())
        if account!=q["scoring_workspace"] or rec["from_workspace"]==account:
            raise ValueError("Wrong destination for checkpoint transfer")
        base=Path("score-inputs")/rec["parent"]
        try:
            existing=json.loads(bytes_at(out,base/"mirror.json"))
        except (FileNotFoundError,modal.exception.NotFoundError):
            existing=None
        if existing and existing!=rec:
            raise ValueError("Score mirror conflicts with an existing immutable receipt")
        if existing is None:
            with out.batch_upload(force=False) as batch:
                for local in directory.rglob("*"):
                    if local.is_file():
                        batch.put_file(local,(base/local.relative_to(directory)).as_posix())
        if json.loads(bytes_at(out,base/"mirror.json"))!=rec:
            raise ValueError("Mirror receipt read-back failed")
        # Scoring also verifies the entire remote checkpoint against this digest manifest before loading.
        print(json.dumps(rec),flush=True)
        return
    if account!=q["training_workspace"]:
        raise ValueError("Wrong source workspace")
    native=modal.Volume.from_name("countdown-maxrl",environment_name="main")
    name,volume,parent,hashes,result=source_record(q,out,native)
    record={"checkpoint_id":q["checkpoint_id"],"parent":name,"from_workspace":account,
            "checkpoint_manifest_sha256":hashlib.sha256(hashes).hexdigest(),"file_hashes":json.loads(hashes)}
    if mode=="get":
        ckpt=directory/"checkpoint"; ckpt.mkdir()
        for f, sha in record["file_hashes"].items():
            write_from(volume,parent/"checkpoint"/f,ckpt/f,sha)
        (directory/"checkpoint-sha256.json").write_bytes(hashes)
        if result is not None: (directory/"result.json").write_bytes(result)
        (directory/"mirror.json").write_text(json.dumps(record,sort_keys=True)+"\n")
    print(json.dumps(record),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("head","get","put"))
    p.add_argument("--directory",type=Path)
    a=p.parse_args();run(a.mode,json.load(sys.stdin),a.directory)
