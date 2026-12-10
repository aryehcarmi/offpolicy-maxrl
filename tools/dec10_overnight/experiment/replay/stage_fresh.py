"""Stage one hash-verified frozen F32 endpoint for conditional unused-panel scoring."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

from collect import PROFILE


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main(seed, account):
    import modal
    if os.environ.get("MODAL_PROFILE") != PROFILE[account] or modal.Workspace.from_context().hydrate().name != account:
        raise ValueError("Unexpected workspace")
    here=Path(__file__).resolve().parent
    art=here.parents[3]
    rel=Path("jobs")/f"cd-{seed}-F32"/"steps/000032"
    source=art/"exports"/rel
    checkpoint=source/"checkpoint"
    hashes=json.loads((source/"checkpoint-sha256.json").read_bytes())
    wanted=json.loads((here/"reference"/str(seed)/"reference.json").read_bytes())["baselines"]["F32"]["checkpoint_id"]
    if json.loads((checkpoint/"maxrl_checkpoint.json").read_bytes())["checkpoint_id"] != wanted:
        raise ValueError("Checkpoint marker differs from frozen F32 completion")
    if {p.name:sha(p) for p in checkpoint.iterdir()} != hashes:
        raise ValueError("Frozen local F32 endpoint differs from its original SHA-256 manifest")
    volume=modal.Volume.from_name("dec10-overnight-exploratory-v1",environment_name="main")
    prefix=Path("inputs/lag-window-v1")/rel
    receipt=(prefix/"staging-receipt.json").as_posix()
    record=dict(source_job=f"cd-{seed}-F32",seed=seed,checkpoint_id=wanted,file_hashes=hashes,
                cohort="added Dec 10, exploratory",purpose="unused-panel frozen Fresh control")
    def read_receipt():
        try:
            return json.loads(b"".join(volume.read_file(receipt)))
        except (FileNotFoundError,modal.exception.NotFoundError):
            return None
    existing=read_receipt()
    if existing is None:
        with volume.batch_upload(force=False) as batch:
            for name in hashes:
                batch.put_file(checkpoint/name,(prefix/"checkpoint"/name).as_posix())
            batch.put_file(source/"checkpoint-sha256.json",(prefix/"checkpoint-sha256.json").as_posix())
            batch.put_file(io.BytesIO(json.dumps(record,sort_keys=True).encode()),receipt)
    if read_receipt()!=record:
        raise ValueError("Remote staging receipt disagrees")
    print(wanted, account,"staged; evaluation verifies all source bytes again",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=range(101,106),required=True)
    p.add_argument("--workspace",choices=PROFILE,required=True)
    args=p.parse_args();main(args.seed,args.workspace)
