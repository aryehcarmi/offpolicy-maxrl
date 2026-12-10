"""Find verified native Set A banks and frozen C/F32 endpoints on the two authorized volumes."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collect import LOCAL, PROFILE, save

REF=Path(__file__).with_name("reference")

def check(account):
    import modal
    if os.environ["MODAL_PROFILE"]!=PROFILE[account] or modal.Workspace.from_context().hydrate().name!=account:
        raise RuntimeError("Wrong workspace")
    volume=modal.Volume.from_name("countdown-maxrl",environment_name="main")
    def read(path):
        try:
            return json.loads(b"".join(volume.read_file(path)))
        except (FileNotFoundError, modal.exception.NotFoundError):
            return None
    def paths(path):
        try:
            return {p.path.strip("/"):p.size for p in volume.listdir(path,recursive=True)}
        except (FileNotFoundError, modal.exception.NotFoundError):
            return {}
    native_banks=paths("lag-window-v1/banks")
    native_jobs=paths("lag-window-v1/jobs")
    def check_seed(seed):
        expected=json.loads((REF/str(seed)/"reference.json").read_bytes())
        banks=native_banks
        counts=[]
        for n in range(1,33):
            prefix=f"lag-window-v1/banks/{seed}/candidates/step-{n+96:06d}"
            if prefix+"/rows.jsonl" in banks and prefix+"/bank.json" in banks:
                counts.append(n)
        baselines={}
        for arm in ("C","F32"):
            source=f"lag-window-v1/jobs/cd-{seed}-{arm}/steps/000032"
            files={k:v for k,v in native_jobs.items() if k.startswith(source+"/checkpoint/")}
            hashes=read(source+"/checkpoint-sha256.json") if files else None
            marker=read(source+"/checkpoint/maxrl_checkpoint.json") if files else None
            want=expected["baselines"][arm]["checkpoint_id"]
            baselines[arm]={"checkpoint_id":want,"available_with_manifest":bool(files and marker and hashes
                and marker.get("checkpoint_id")==want and isinstance(hashes.get("model.safetensors"),str)
                and source+"/checkpoint/model.safetensors" in files)}
        return str(seed), {"archived_bank_steps_listed":counts, "baselines":baselines}
    with ThreadPoolExecutor(max_workers=5) as workers:
        data=dict(workers.map(check_seed,range(101,106)))
    save(LOCAL/account/"native-input-inventory.json",data)
    print(account,[(seed,len(v["archived_bank_steps_listed"]),[arm for arm,b in v["baselines"].items() if b["available_with_manifest"]]) for seed,v in data.items()],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",choices=PROFILE);args=p.parse_args()
    if args.workspace: check(args.workspace)
    else:
        def launch(a):
            return subprocess.run([sys.executable,__file__,"--workspace",a],
                env={**os.environ,"MODAL_PROFILE":PROFILE[a],"MODAL_ENVIRONMENT":"main","PYTHONDONTWRITEBYTECODE":"1"}).returncode
        with ThreadPoolExecutor(max_workers=2) as workers: raise SystemExit(max(workers.map(launch,PROFILE)))
