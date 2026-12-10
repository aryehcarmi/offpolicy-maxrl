import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_bytes())
def build():
    seed=ROOT/"banks/B/104"
    h={}
    for step in range(97,105):
        folder=seed/f"candidates/step-{step:06}"
        if step>=100:
            assert not folder.exists()
            continue
        expected=read(folder/"bank.json")["rows_sha256"]
        assert hashlib.sha256((folder/"rows.jsonl").read_bytes()).hexdigest()==expected
        h[str(step)]=expected
    assert read(seed/"collection.json")["downloaded_steps"]==27
    manifest=dict(id="extension-b104-shard0-a2",cohort="added Dec 10, exploratory, post-cutoff extension",
                  seed=104,global_steps=[100,101,102,103,104],responses=1280,workspace="aryehcarmi",
                  original_rows_sha256=h,original_job="2-countdown-104-B-sampler96-0-generate-s0-a1",
                  writable_volume="dec10-b104-private-recovery-v1",gpu="A10",max_seconds=4500,
                  cap_usd=3,reservation_usd=1.30*4800/3600)
    audits=ROOT/"extension"/manifest["id"]
    audits.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode()
    for p,data in ((HERE/"manifest.json",raw),(audits/"manifest.json",raw),
                   (audits/"original-collection.json",(seed/"collection.json").read_bytes())):
        if p.name=="original-collection.json" and p.is_file():
            continue
        if p.is_file():assert data==p.read_bytes()
        else:p.write_bytes(data)
    return manifest
if __name__=="__main__":
    print(json.dumps(build(),sort_keys=True))
