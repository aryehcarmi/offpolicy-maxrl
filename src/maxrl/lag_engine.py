"""Frozen branch definitions and SGD for the genuine-lag training experiments."""

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass

import numpy as np

from .mechanism import derived_seed, multiplier

COUNTDOWN = {
    "Fork",
    "Old-probes",
    "C",
    "M-raw",
    "M-match",
    "S-match",
    "F32",
    "R2",
    "Refresh-once",
    "Spend-on-training",
    "F160",
}
SORTING = {"Calibrate", "C", "Fresh", "SNIS", "M-match", "Oracle-match", "Oracle-shuffle"}
MATCHED = {"M-match", "S-match", "Spend-on-training", "Oracle-match", "Oracle-shuffle"}


@dataclass(frozen=True)
class RunManifest:
    task: str
    arm: str
    seed: int
    base_commit: str
    inputs: dict[str, str]
    lr: float | None = None
    version: int = 1

    def __post_init__(self):
        if self.version != 1 or not re.fullmatch(r"[0-9a-f]{40}", self.base_commit):
            raise ValueError("A version-1 manifest must pin a full Git commit")
        if self.task not in {"countdown", "sorting"}:
            raise ValueError(f"Unknown task {self.task!r}")
        if self.arm not in (COUNTDOWN if self.task == "countdown" else SORTING):
            raise ValueError(f"Unknown {self.task} arm {self.arm!r}")
        if not isinstance(self.inputs, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and v for k, v in self.inputs.items()
        ):
            raise ValueError("Inputs must map names to paths")
        if self.task == "countdown":
            valid = self.seed in range(101, 106) and self.lr is None
        elif self.arm == "Calibrate":
            valid = self.lr is None and self.seed in (17, 62352)
        elif self.seed == 17:
            valid = self.arm in {"C", "Fresh", "SNIS"} and self.lr in (1e-6, 1e-5, 1e-4)
        else:
            valid = self.seed in range(201, 206) and self.lr is None
        if not valid:
            raise ValueError("Seed or learning rate outside the prespecified design")

    @property
    def key(self):
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    @property
    def end(self):
        if self.task == "sorting":
            return 32 if self.seed == 17 else 64
        return {"R2": 64, "F160": 160}.get(self.arm, 32)

    @property
    def validation_steps(self):
        if self.task == "sorting":
            return (0, 16, 24, 32) if self.seed == 17 else (0, 16, 32, 48, 64)
        if self.arm == "F160":
            return (40, 80, 120, 160)
        stride = 16 if self.arm == "R2" else 8
        return tuple(range(0, self.end + 1, stride))

    def batch_step(self, local_step):
        """Original global candidate update, or local sorting update."""
        if not 1 <= local_step <= self.end:
            raise ValueError("Local step outside the arm")
        if self.task == "sorting":
            return local_step
        if self.arm == "Fork":
            return 64 + local_step
        idx = (local_step + 1) // 2 if self.arm == "R2" else local_step
        return 96 + idx


def derangement(n, seed, step):
    if n < 2:
        raise ValueError("A derangement needs at least two prompts")
    rng = np.random.default_rng(derived_seed(seed, "lag-window-v1", "shuffle", step))
    indices = np.arange(n)
    while True:
        perm = rng.permutation(n)
        if np.all(perm != indices):
            return perm


def probe_rates(candidates, probes, expected):
    if len(candidates) != len(probes):
        raise ValueError("Probe and candidate prompt counts differ")
    rates = []
    for batch, group in zip(candidates, probes, strict=True):
        if len(group) != expected or any(
            r.puzzle_id != batch[0].puzzle_id or r.prompt_ids != batch[0].prompt_ids for r in group
        ):
            raise ValueError("Probes must match prompt identities and the prespecified size")
        rates.append(sum(r.reward for r in group) / expected)
    return rates


def gradient_groups(
    arm,
    candidates,
    *,
    seed,
    step,
    old=None,
    current=None,
    old_rates=None,
    current_rates=None,
    equal_policies=False,
):
    """Return groups of eight and their detached estimator/scalar specifications."""
    if not candidates or any(len(g) != 8 for g in candidates):
        raise ValueError("Expected eight independent candidates per puzzle")
    count = len(candidates)
    method = {"F32": "fresh", "F160": "fresh", "Fresh": "fresh", "SNIS": "snis"}.get(arm, "count")
    specs = [(method, 1.0)] * count
    if old is not None or current is not None:
        if old is None or current is None:
            raise ValueError("Both independent probe sets are required")
        ids = [r.sample_id for bank in (candidates, old, current) for g in bank for r in g]
        if len(ids) != len(set(ids)):
            raise ValueError("Candidate and probe draws must be disjoint")
        old_rates = probe_rates(candidates, old, 16)
        current_rates = probe_rates(candidates, current, 16)
    if arm == "Spend-on-training":
        if old is None or current is None:
            raise ValueError("Direct training needs all forty responses per puzzle")
        groups, specs = [], []
        for c, o, n in zip(candidates, old, current, strict=True):
            groups.extend((c, o[:8], o[8:], n[:8], n[8:]))
            specs.extend([("count", 1.0)] * 3 + [("fresh", 1.0)] * 2)
        return groups, specs, {}
    if arm not in {"M-raw", "M-match", "S-match", "Oracle-match", "Oracle-shuffle"}:
        return candidates, specs, {}
    if equal_policies:
        weights = np.ones(count)
    else:
        if (
            old_rates is None
            or current_rates is None
            or len(old_rates) != count
            or len(current_rates) != count
        ):
            raise ValueError("Correction requires a sampler and current solve rate for each puzzle")
        weights = multiplier(current_rates, old_rates)
    perm = derangement(count, seed, step) if arm in {"S-match", "Oracle-shuffle"} else np.arange(count)
    applied = weights[perm]
    diag = dict(
        old_rates=old_rates,
        current_rates=current_rates,
        multipliers=weights.tolist(),
        assignment=perm.tolist(),
        applied_multipliers=applied.tolist(),
    )
    return candidates, [(method, float(w)) for w in applied], diag


def apply_update(model, groups, specs, lr, *, target_length=None, scorer=None):
    """Plain FP32 SGD; record the pre-step norm and measure the rounded displacement."""
    import torch

    from .saved_trajectory import success_weight_stats
    from .train import accumulate_gradient

    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected positive finite learning rate")
    if target_length is not None and (not math.isfinite(target_length) or target_length < 0):
        raise ValueError("Invalid reference length")
    params = list(model.parameters())
    if any(p.dtype != torch.float32 or not p.requires_grad for p in params):
        raise ValueError("This experiment requires full-parameter FP32 SGD")
    model.zero_grad(set_to_none=True)
    summary, logs = accumulate_gradient(model, groups, "count", 1, group_specs=specs, scorer=scorer)
    norm = summary["gradient_norm"]
    rate = lr if target_length is None else (target_length / norm if norm else 0.0)
    requested = lr * norm if target_length is None else target_length
    if not math.isfinite(rate) or not math.isfinite(requested):
        raise FloatingPointError("Nonfinite SGD scale")
    sq = torch.zeros((), device=params[0].device, dtype=torch.float64)
    with torch.no_grad():
        # Chunk the snapshot for very large embeddings. add_ is the same single
        # rounded FP32 operation used by the existing momentum-free SGD trainer.
        for p in params:
            if p.grad is None or rate == 0:
                continue
            if not p.is_contiguous() or not p.grad.is_contiguous():
                raise ValueError("Expected contiguous Qwen parameters and gradients")
            flat, grad = p.view(-1), p.grad.view(-1)
            for i in range(0, flat.numel(), 1 << 20):
                block = flat[i : i + (1 << 20)]
                before = block.double()
                block.add_(grad[i : i + (1 << 20)], alpha=-rate)
                delta = before.sub_(block)
                sq += torch.dot(delta, delta)
    realized = math.sqrt(sq.item())
    if not math.isfinite(realized):
        raise FloatingPointError("Nonfinite realized parameter displacement")
    model.zero_grad(set_to_none=True)
    k = [sum(r.reward for r in g) for g in groups]
    return {
        **summary,
        "rate": rate,
        "requested_displacement": requested,
        "realized_displacement": realized,
        "zero_step": realized == 0,
        "realized_over_requested": realized / requested if requested else None,
        "success_weight_ess": success_weight_stats(groups, logs)["ess"],
        "zero_success_frequency": k.count(0) / len(k),
        "one_success_frequency": k.count(1) / len(k),
    }
