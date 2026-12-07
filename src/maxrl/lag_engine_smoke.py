"""Exercise the pinned GPU backend, whole-response scores, SGD and checkpoint reload."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .config import load_config
from .data import Puzzle
from .model import checkpoint_id, load_policy, save_policy, sequence_logprobs
from .replay import score_log_weights
from .rollout import sample_puzzle
from .schema import read_responses
from .train import update_policy


def smoke(out, *, device="cuda", checkpoint=None, rows=None):
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The GPU smoke test requires a visible CUDA device")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(Path(__file__).resolve().parents[2] / "configs/main.json")
    path = checkpoint or cfg.model
    revision = None if checkpoint else cfg.revision
    identity = checkpoint_id(path, revision)
    model, tokenizer = load_policy(path, revision=revision, device=device)
    if rows:
        examples = list(read_responses(rows))
        if not examples or any(r.checkpoint_id != identity for r in examples):
            raise ValueError("Self-rescore requires the exact checkpoint used for these rows")
    else:
        examples = sample_puzzle(
            model,
            tokenizer,
            Puzzle("2-3-4=9", [2, 3, 4], 9),
            8,
            checkpoint_id=identity,
            pool="smoke",
            seed=62396,
            microbatch=8,
        )
    maximum = float(abs(score_log_weights(model, examples, 1)).max())
    if maximum > 0.01:
        raise FloatingPointError(f"Lag-zero self-rescore maximum {maximum} exceeds 0.01")
    # A positive synthetic reward exercises backward even if the sampled puzzle has no hits.
    # These rows are strictly a smoke fixture, never inputs to a scientific run.
    fixture = [replace(r, reward=int(i == 0)) for i, r in enumerate(examples[:8])]
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-6)
    before = float(sequence_logprobs(model, fixture[:1]).detach().item())
    stats, _ = update_policy(model, optimizer, [fixture], "count", 1)
    after = float(sequence_logprobs(model, fixture[:1]).detach().item())
    if not stats["gradient_norm"] > 0 or before == after:
        raise FloatingPointError("The smoke step did not change the fixture score")
    with TemporaryDirectory(dir=out) as tmp:
        saved = Path(tmp) / "policy"
        save_policy(model, tokenizer, saved, "lag-window-smoke/step-000001")
        del optimizer, model
        restored, _ = load_policy(saved, device=device)
        restored_score = float(sequence_logprobs(restored, fixture[:1]).detach().item())
        if checkpoint_id(saved) != "lag-window-smoke/step-000001" or abs(restored_score - after) > 1e-8:
            raise RuntimeError("Checkpoint identity or sequence score changed on reload")
    record = dict(
        checkpoint_id=identity,
        max_abs_self_log_ratio=maximum,
        rows=len(examples),
        synthetic_backward_gradient_norm=stats["gradient_norm"],
        score_before=before,
        score_after=after,
        restored_score=restored_score,
        device=device,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        hardware=torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
    )
    (out / "smoke.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--rows", type=Path)
    print(json.dumps(smoke(**vars(parser.parse_args())), allow_nan=False))


if __name__ == "__main__":
    main()
