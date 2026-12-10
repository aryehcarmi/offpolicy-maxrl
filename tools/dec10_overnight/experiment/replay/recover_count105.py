"""Check local provenance, or copy the one authorized final Count checkpoint to the private overnight volume."""
import argparse
import hashlib
import io
import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

HERE=Path(__file__).resolve().parent
ART=HERE.parents[3]
OVERNIGHT=HERE.parents[1]
JOB="cd-105-C"
BASE="jobs/"+JOB
STEP=BASE+"/steps/000032"
TARGET="inputs/lag-window-v1/"+STEP
VOLUME="dec10-overnight-exploratory-v1"
HFILES={"added_tokens.json","chat_template.jinja","config.json","generation_config.json",
        "maxrl_checkpoint.json","merges.txt","model.safetensors","special_tokens_map.json",
        "tokenizer.json","tokenizer_config.json","vocab.json"}


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def provenance():
    release=read(ART/"result-receipts"/(JOB+".json"))
    completion=read(ART/BASE/"complete.json")
    manifest=read(ART/BASE/"manifest.json")
    metrics=read(ART/STEP/"metrics.json")
    request=read(ART/"controller/requests"/(JOB+".1.json"))
    local=read(HERE/"reference/105/reference.json")["baselines"]["C"]
    key=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    entries=[BASE+"/manifest.json",BASE+"/complete.json",STEP+"/metrics.json"]
    if any(sha(ART/item)!=release["files"].get(item) for item in entries):
        raise ValueError("Frozen local files differ from prior release receipt")
    if (release["job"],release["lane"],release["manifest_key"])!=(JOB,"a1",key):
        raise ValueError("Unexpected native lane or expected manifest")
    if request["job"]!=JOB or request["manifest"]!=manifest or (
            manifest["task"],manifest["arm"],manifest["seed"])!=("countdown","C",105):
        raise ValueError("Unexpected local native request or job")
    if local!=completion or completion["manifest_key"]!=key or completion["step"]!=32 or (
            completion["checkpoint"]!="steps/000032/checkpoint" or
            completion["checkpoint_id"]!=f"lag-window-v1/{key}/step-000032" or
            metrics["checkpoint_id"]!=completion["checkpoint_id"] or metrics["manifest_key"]!=key):
        raise ValueError("Independent local checkpoint identities disagree")
    cfg=read(ART/"controller/a1.json")
    relay=read(ART/"controller/relay.json")
    lane=relay["lanes"]["a1"]
    if (cfg["lane"],lane["kind"],cfg["s3_workspace"].rstrip("/"),cfg["region"])!=(
            "a1","s3",lane["uri"].rstrip("/"),lane["region"]):
        raise ValueError("Native and relay storage configuration disagree")
    profile=relay["producer_read_profiles"].get("a1")
    if not profile or not Path(cfg["aws_cli"]).is_file():
        raise ValueError("Native lane producer-reader profile or AWS CLI is unavailable")
    src=urlsplit(cfg["s3_workspace"])
    if src.scheme!="s3" or not src.netloc or not src.path.strip("/") or src.query or src.fragment:
        raise ValueError("Invalid native producer location")
    return cfg, profile, src, release, completion, entries


def run():
    cfg,profile,src,release,completion,entries=provenance()
    if os.environ.get("MODAL_PROFILE")!="acarmi":
        raise ValueError("This copy requires the acarmi Modal profile")
    import modal
    if modal.Workspace.from_context().hydrate().name!="acarmi":
        raise ValueError("The authenticated Modal workspace differs")
    vol=modal.Volume.from_name(VOLUME,environment_name="main",create_if_missing=False)
    def get(key,path):
        # Exact GetObject requests only. No list, writes, EC2, controller, or compute calls.
        metadata={*entries,BASE+"/resume.json",STEP+"/checkpoint-sha256.json"}
        source_file=key.removeprefix(STEP+"/checkpoint/")
        if key not in metadata and (source_file not in HFILES or key!=STEP+"/checkpoint/"+source_file):
            raise ValueError("Unexpected S3 key outside this endpoint")
        cmd=[cfg["aws_cli"],"--profile",profile,"--region",cfg["region"],"--no-cli-pager",
             "s3api","get-object","--bucket",src.netloc,"--key",src.path.strip("/")+"/"+key,str(path)]
        r=subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        if r.returncode:
            err=r.stderr.decode(errors="replace")
            code=re.search(r"\(([A-Za-z0-9.]+)\)",err)
            raise RuntimeError(f"Reading {key} failed: {code.group(1) if code else 'CLI or credential error'}")
    with TemporaryDirectory(prefix="dec10-original-count-105-") as temp:
        tmp=Path(temp)
        for key in entries:
            path=tmp/Path(key).name
            get(key,path)
            if sha(path)!=release["files"][key]:
                raise ValueError(f"Native source metadata differs from release: {key}")
        get(BASE+"/resume.json",tmp/"resume.json")
        get(STEP+"/checkpoint-sha256.json",tmp/"checkpoint-sha256.json")
        resume=read(tmp/"resume.json")
        hashes=read(tmp/"checkpoint-sha256.json")
        if ((resume["step"],resume["manifest_key"],resume["checkpoint_id"])!=
                (32,completion["manifest_key"],completion["checkpoint_id"]) or hashes!=resume.get("hashes") or
                set(hashes)!=HFILES or not all(isinstance(h,str) and re.fullmatch(r"[0-9a-f]{64}",h) for h in hashes.values())):
            raise ValueError("Native step-32 checksum manifest disagrees with durable producer checkpoint receipt")
        mount=tmp/"checkpoint";mount.mkdir()
        for name,digest in sorted(hashes.items()):
            get(STEP+"/checkpoint/"+name,mount/name)
            if sha(mount/name)!=digest:
                raise ValueError(f"Native checkpoint hash differs: {name}")
        if read(mount/"maxrl_checkpoint.json")["checkpoint_id"]!=completion["checkpoint_id"]:
            raise ValueError("Recovered model marker differs from original final Count endpoint")
        receipt=dict(source_job=JOB,seed=105,source_lane="a1",checkpoint_id=completion["checkpoint_id"],
                     checkpoint_manifest_sha256=sha(tmp/"checkpoint-sha256.json"),file_hashes=hashes,
                     cohort="added Dec 10, exploratory",purpose="unused-panel frozen Count control")
        receipt_bytes=(json.dumps(receipt,sort_keys=True)+"\n").encode()
        receipt_path=TARGET+"/staging-receipt.json"
        try:
            prior=b"".join(vol.read_file(receipt_path))
        except (FileNotFoundError,modal.exception.NotFoundError):
            prior=None
        if prior is None:
            with vol.batch_upload(force=False) as batch:
                for name in sorted(hashes):
                    batch.put_file(mount/name,TARGET+"/checkpoint/"+name)
                batch.put_file(tmp/"checkpoint-sha256.json",TARGET+"/checkpoint-sha256.json")
                batch.put_file(io.BytesIO(receipt_bytes),receipt_path)
        elif prior!=receipt_bytes:
            raise ValueError("Existing destination receipt differs")
        if b"".join(vol.read_file(receipt_path))!=receipt_bytes or (
                b"".join(vol.read_file(TARGET+"/checkpoint-sha256.json"))!=(tmp/"checkpoint-sha256.json").read_bytes()):
            raise ValueError("Destination metadata differs")
        for name,digest in sorted(hashes.items()):
            h=hashlib.sha256()
            for block in vol.read_file(TARGET+"/checkpoint/"+name):
                h.update(block)
            if h.hexdigest()!=digest:
                raise ValueError(f"Destination bytes differ: {name}")
        from collect import save
        save(OVERNIGHT/"collected/acarmi/count105-recovery.json",dict(**receipt,verified=True))
    print("Original Count seed 105 update 32 verified at source and destination.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--copy",action="store_true",help="Download the one native checkpoint and stage it in private acarmi.")
    args=p.parse_args()
    if args.copy:
        run()
    else:
        provenance()
        print("Offline provenance check passed for cd-105-C update 32. No network access.")
