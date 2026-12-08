"""Exercise original shard validation and atomic publication on the actual worker volume."""

from pathlib import Path
import json
import subprocess
import sys

import modal
from scripts import modal_countdown as matrix

repo = Path(__file__).resolve().parents[1]
volume = modal.Volume.from_name(matrix.VOLUME_NAME)
app = modal.App("maxrl-lag-storage-check", tags={"study": "lag-window-v1"})
image = matrix.build_image(repo) if modal.is_local() else None


def verify(output):
    from tempfile import TemporaryDirectory
    import fcntl
    import hashlib
    from maxrl.lag_data import prepare_banks, bank_path, freeze_json
    from maxrl.schema import read_responses, write_responses

    root = Path("/countdown/lag-window-v1")
    output = Path(output)
    with TemporaryDirectory(dir=root, prefix=".verify-") as tmp:
        temp = Path(tmp)
        with (temp / "owner").open("wb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare_banks(
                "recover",
                output,
                output / "checkpoints/step-000064",
                Path("/countdown/data/manifest.json"),
                temp,
                97,
                97,
                "cpu",
            )
            cfg = json.loads((output / "run.json").read_text())
            shard = bank_path(temp, "candidates", cfg["config"]["seed"], 97) / "rows.jsonl"
            rows = list(read_responses(shard))
            demo = temp / "eval.jsonl"
            write_responses(demo, rows, exclusive_writer=True)
            if list(read_responses(demo)) != rows or len(rows) != 256:
                raise ValueError("Volume publication changed the original rows")
            freeze_json(temp / "frozen.json", {"count": len(rows)})
            freeze_json(temp / "frozen.json", {"count": len(rows)})
            report = dict(
                rows=len(rows),
                seed=cfg["config"]["seed"],
                shard_sha256=hashlib.sha256(shard.read_bytes()).hexdigest(),
            )
    return report


@app.function(image=image, cpu=2, memory=8192, timeout=600, retries=0, volumes={"/countdown": volume})
def remote(output):
    volume.reload()
    import os

    env = {**os.environ, "PYTHONPATH": matrix.TEST_SDK}
    result = subprocess.run(
        [
            str(matrix.REMOTE_REPO / ".venv/bin/python"),
            "-m",
            "scripts.lag_ops_volume_check",
            "--check",
            output,
        ],
        cwd=matrix.REMOTE_REPO,
        env=env,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(result.stderr[-3500:])
    return json.loads(result.stdout.splitlines()[-1])


@app.local_entrypoint()
def main(output: str):
    print(json.dumps(remote.remote(output)))


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--check":
    print(json.dumps(verify(sys.argv[2])))
