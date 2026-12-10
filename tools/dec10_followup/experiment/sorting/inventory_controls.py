"""List final C and Fresh checkpoint filenames from the original volume without reading weights."""
import json
import os
import time
from pathlib import Path

import modal

profile=os.environ["MODAL_PROFILE"]
if profile not in ("acarmi","profile-secondary"):
    raise ValueError("Unsupported workspace profile")
vol=modal.Volume.from_name("countdown-maxrl",environment_name="main")
def inventory(job):
    root=f"lag-window-v1/jobs/{job}"
    try:
        entries=vol.listdir(root+"/steps/000064/checkpoint")
        names={Path(e.path).name for e in entries}
        if not any(n.endswith((".safetensors",".bin")) for n in names):
            return job,"weights missing"
        complete=json.loads(b"".join(vol.read_file(root+"/complete.json")))
        if complete["step"]!=64:
            return job,"unexpected checkpoint step"
        return job,"listed"
    except (modal.exception.NotFoundError,FileNotFoundError) as exc:
        return job,"absent"
jobs=[f"sort-{seed}-{arm}" for arm in ("C","Fresh") for seed in range(201,206)]
directories={Path(e.path).name for e in vol.listdir("lag-window-v1/jobs")}
found={}
for job in jobs:
    if job not in directories:
        found[job]="absent"
        continue
    time.sleep(1)
    key,val=inventory(job)
    found[key]=val
print(json.dumps(dict(profile=profile,checkpoints=found)))
