"""Exercise the full archived baseline and the first optimizer update on the capped-run image."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools.exploratory_count import launch

PROTOCOL = "november-seed17-count-first-update-v1"
OUTPUT = launch.RECEIPTS.parent


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def response_summary(path):
    full, tokens = hashlib.sha256(), hashlib.sha256()
    successes = set()
    responses = solves = 0
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            responses += 1
            solves += row["reward"]
            if row["reward"]:
                successes.add(row["puzzle_id"])
            for field in ("pool", "sample_id"):
                row[field] = row[field].split("/", 1)[1]
            for digest in (full, tokens):
                if digest is tokens:
                    del row["sampler_logprobs"]
                digest.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")
    return dict(responses=responses, successful_responses=solves, puzzles_with_any_success=len(successes),
                all_fields_sha256=full.hexdigest(), except_sampler_logprobs_sha256=tokens.hexdigest())


def run_first_update(out):
    import torch
    from maxrl import train as trainer
    from maxrl.config import Runtime, load_config
    from tools.exploratory_count.cap_diagnostics import instrument_weights

    class FirstUpdateSaved(BaseException):
        """Leave the full 96-update configuration after its first durable training event."""

    log_event = trainer.log_event

    def stop_after_first(directory, event):
        log_event(directory, event)
        if event["split"] == "train" and event["step"] == 1:
            raise FirstUpdateSaved()

    repo = launch.REMOTE
    launch.validate_inputs(repo)
    config = load_config(repo / "configs/tune.json", lr=1e-6)
    runtime = Runtime(device="cuda", dtype="float32", generation_batch=8, score_batch=1,
                      hourly_usd=launch.PRICE)
    try:
        with instrument_weights(out, method="count"), patch.object(trainer, "log_event", stop_after_first):
            trainer.train(config, runtime, repo / "data/manifest.json", out)
    except FirstUpdateSaved:
        pass
    events = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    measurements = [json.loads(x) for x in (out / "step-length.jsonl").read_text().splitlines()]
    if ([(x["split"], x["step"]) for x in events] != [("validation", 0), ("train", 1)]
            or len(measurements) != 1 or measurements[0]["step"] != 1):
        raise ValueError("Expected a complete baseline and exactly one recorded update")
    validation, train = events
    if (validation["responses"], train["responses"]) != (1024, 256) or not math.isfinite(train["gradient_norm"]):
        raise ValueError("Unexpected counts or nonfinite gradient on the parity run")
    paths = ["responses/validation-000000.jsonl", "responses/train-000001.jsonl"]
    shards = {k: response_summary(out / k) for k in paths}
    for record, key in zip(events, paths, strict=True):
        if record["responses"] != shards[key]["responses"]:
            raise ValueError(f"Shard size differs from training record for {key}")
    return dict(result="passed", protocol=PROTOCOL, seed=config.seed, lr=config.lr, method=config.method,
                gpu=torch.cuda.get_device_name(0), optimizer_updates=1, validation_n=validation["responses"],
                training_n=train["responses"], gradient_norm=train["gradient_norm"], baseline=validation,
                first_update=train, step_length=measurements[0], response_shards=shards,
                sha256={k: sha(out / k) for k in paths + ["step-length.jsonl", "metrics.jsonl",
                                                          "run.json", "responses/weights-000001.csv"]})


def mounted_check():
    import modal
    volume = modal.Volume.from_name(launch.APP)
    try:
        with TemporaryDirectory(dir=launch.MOUNT, prefix="november-parity-smoke-") as tmp:
            out = Path(tmp) / "output"
            cmd = [str(launch.REMOTE / ".venv/bin/python"), "-m", "tools.exploratory_count.parity_smoke",
                   "--worker-out", str(out)]
            subprocess.run(cmd, cwd=launch.REMOTE, check=True)
            volume.commit()
            volume.reload()
            result = json.loads((out / "smoke.json").read_bytes())
            if any(sha(out / key) != expected for key, expected in result["sha256"].items()):
                raise ValueError("A parity smoke artifact differs after Volume commit and reload")
            return result
    finally:
        volume.commit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_out:
        out = args.worker_out
        if out.name != "output" or out.parent.parent != launch.MOUNT or not out.parent.name.startswith("november-parity-smoke-"):
            raise ValueError("Expected an isolated parity smoke directory")
        launch.atomic_json(out / "smoke.json", run_first_update(out))
        return

    import modal
    from tools.exploratory_count import capped
    if os.environ.get("MODAL_PROFILE") != launch.PROFILE or modal.Workspace.from_context().hydrate().name != launch.WORKSPACE:
        raise ValueError("Select the workspace that owns the original exploratory Volume")
    output = OUTPUT / "november-parity-smoke.json"
    submitted = OUTPUT / "november-parity-call.json"
    reference = json.loads((OUTPUT / "november-seed17-count-1e-6-reference.json").read_bytes())
    with TemporaryDirectory(prefix="november-count-parity-") as tmp:
        stage = Path(tmp)
        launch.frozen_checkout(stage)
        binding = dict(source=launch.SOURCE, trainer_commit=launch.TRAINER_COMMIT, workspace=launch.WORKSPACE,
                       volume=launch.APP, tooling_sha256=capped.tooling_digest(),
                       staged_source_sha256=capped.staged_source_sha256(stage))
        if submitted.exists():
            info = json.loads(submitted.read_bytes())
            if any(info[k] != v for k, v in binding.items()):
                raise ValueError("An existing parity run belongs to a different package")
            call = modal.FunctionCall.from_id(info["call_id"])
            result = call.get()
        else:
            app = modal.App("countdown-november-first-update-smoke")
            image = capped.build_image(stage)
            check = app.function(image=image, gpu="A10", cpu=(2, 2), memory=(16384, 16384), timeout=7200,
                                 retries=0, serialized=True, volumes={str(launch.MOUNT): modal.Volume.from_name(launch.APP)})(mounted_check)
            with modal.enable_output(), app.run(detach=True):
                call = check.spawn()
                info = {**binding, "call_id": call.object_id, "started_at": launch.utc()}
                launch.atomic_json(submitted, info)
                result = call.get()
    comparisons = {}
    for k, smoke in result["response_shards"].items():
        old = reference["normalized_response_shards"]["output/" + k]
        comparisons[k] = {f: old[f] == smoke[f] for f in
                          ("responses", "successful_responses", "puzzles_with_any_success",
                           "all_fields_sha256", "except_sampler_logprobs_sha256")}
    previous = reference["training_step_1"]["gradient_norm"]
    result.update(info, verified_at=datetime.now(timezone.utc).isoformat(),
                  archival_comparison=dict(archived_gradient_norm=previous,
                      gradient_norm_delta=result["gradient_norm"] - previous, shards=comparisons,
                      archived_pass1=reference["validation_step_0"]["pass@1"],
                      archived_pass8=reference["validation_step_0"]["pass@8"]))
    launch.atomic_json(output, result)
    print(json.dumps(result["archival_comparison"], indent=2))


if __name__ == "__main__":
    main()
