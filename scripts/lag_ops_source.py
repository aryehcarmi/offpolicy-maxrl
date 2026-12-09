"""Inventory and transfer the frozen historical inputs between named Modal workspaces."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import modal


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(volume, name):
    return b"".join(volume.read_file(name))


def source_index(volume, split):
    split_hash = digest(split)
    names = [e.path for e in volume.listdir("/") if e.path.startswith("matrix-")]

    def check(name):
        record = json.loads(fetch(volume, name + "/attempt.json"))
        if (record.get("matrix_stage"), record.get("method"), record.get("status")) != (
            "main",
            "count",
            "completed",
        ):
            return None
        seed = record["seed"]
        if (
            record["trial"] != f"main/count-{seed}"
            or record["rate"] != 1e-6
            or record["manifest_sha256"] != split_hash
            or record["attempt_id"] != name
        ):
            raise ValueError(f"Incorrect original run identity {name}")
        raw = fetch(volume, name + "/output/run.json")
        hashes = record["sha256"]
        if hashlib.sha256(raw).hexdigest() != hashes["output/run.json"]:
            raise ValueError(f"Run record hash differs {name}")
        run = json.loads(raw)
        cfg = run["config"]
        if (
            cfg["seed"],
            cfg["method"],
            cfg["lr"],
            cfg["prompts_per_step"],
            cfg["responses_per_prompt"],
            cfg["refresh_every"],
            cfg["revision"],
            run["runtime"]["dtype"],
        ) != (seed, "count", 1e-6, 32, 8, 64, "c1899de289a04d12100db370d81485cdf75e47ca", "float32"):
            raise ValueError(f"Unexpected training configuration {name}")
        steps = [s for s in (64, 96) if f"{run['run_id']}/step-{s:06d}" in record["verified_checkpoints"]]
        if 64 not in steps:
            raise ValueError(f"Missing original sampler {name}")
        needed = {"output/run.json", "output/metrics.jsonl"}
        for step in steps:
            prefix = f"output/checkpoints/step-{step:06d}/"
            keys = {k for k in hashes if k.startswith(prefix)}
            if prefix + "model.safetensors" not in keys:
                raise ValueError(f"Missing original weights {name}")
            needed.update(keys)
        needed.update(f"output/responses/train-{s:06d}.jsonl" for s in range(65, 129))
        candidate_entries = {Path(e.path).name for e in volume.listdir(name + "/output/responses")}
        missing = [p for p in needed if "responses/" in p and Path(p).name not in candidate_entries]
        if missing:
            raise FileNotFoundError(missing)
        return seed, dict(
            attempt=name,
            run_id=run["run_id"],
            original_commit=record["git_commit"],
            split_sha256=split_hash,
            retained_steps=steps,
            files={p: hashes[p] for p in sorted(needed)},
            attempt_sha256=hashlib.sha256(fetch(volume, name + "/attempt.json")).hexdigest(),
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [r for r in pool.map(check, names) if r]
    if sorted(s for s, _ in rows) != list(range(101, 106)):
        raise ValueError("Expected one completed original Count run for each seed 101–105")
    return {str(s): v for s, v in sorted(rows)}


def install(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(f"Different immutable file at {path}")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(raw)
    try:
        path.hardlink_to(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def transfer(volume, item, workspace, upload, remote_prefix, seed):
    attempt = item["attempt"]
    local = workspace / "source" / seed / attempt
    files = dict(item["files"], **{"attempt.json": item["attempt_sha256"]})

    def download(pair):
        name, sha = pair
        path = local / name
        if path.exists() and digest(path) == sha:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with tmp.open("w+b") as output:
                volume.read_file_into_fileobj(f"{attempt}/{name}", output)
            if digest(tmp) != sha:
                raise ValueError(f"Archive hash mismatch for {attempt}/{name}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    if upload:
        for name, sha in files.items():
            if digest(local / name) != sha:
                raise ValueError(f"Invalid staged file {seed}/{name}")
        prefix = f"{remote_prefix}/source/{seed}/{attempt}"
        receipt = json.dumps(files, sort_keys=True).encode()
        try:
            existing = fetch(volume, prefix + "/verified-files.json")
        except FileNotFoundError:
            existing = None
        if existing is not None:
            if existing != receipt:
                raise ValueError("Published different source receipt")
            return
        import io

        with volume.batch_upload() as batch:
            for name in files:
                batch.put_file(local / name, f"{prefix}/{name}")
            batch.put_file(io.BytesIO(receipt), f"{prefix}/verified-files.json")
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(download, files.items()))
        install(local / "verified-files.json", json.dumps(files, sort_keys=True).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["index", "download", "upload"])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--seed", choices=[str(i) for i in range(101, 106)])
    parser.add_argument("--remote-prefix", default="lag-window-v1")
    args = parser.parse_args()
    v = modal.Volume.from_name("countdown-maxrl")
    index = args.workspace / "inventory" / "sources.json"
    if args.action == "index":
        install(
            index, (json.dumps(source_index(v, args.split), sort_keys=True, indent=2) + "\n").encode()
        )
    else:
        if not args.seed:
            parser.error("--seed is required for transfer")
        transfer(
            v,
            json.loads(index.read_bytes())[args.seed],
            args.workspace,
            args.action == "upload",
            args.remote_prefix,
            args.seed,
        )
    print(f"{args.action} complete {args.seed or index}", flush=True)


if __name__ == "__main__":
    main()
