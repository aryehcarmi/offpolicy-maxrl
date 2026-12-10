"""Observe the original Count SGD step and retain one diagnostic row per update."""

from contextlib import contextmanager
from functools import wraps
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import torch


@torch.no_grad()
def measured_length(before):
    # Parameters are FP32 on one device. Subtract their actual before/after values
    # in FP64, accumulating in bounded blocks after the original update succeeds.
    if not before:
        return 0.0
    total = torch.zeros((), dtype=torch.float64, device=before[0][0].device)
    for parameter, saved in before:
        new = parameter.detach().view(-1)
        old = saved.view(-1)
        for off in range(0, old.numel(), 1 << 20):
            section = slice(off, off + (1 << 20))
            delta = old[section].to(device=new.device, dtype=torch.float64)
            delta.sub_(new[section])
            total.add_(torch.dot(delta, delta))
    return math.sqrt(total.item())


@contextmanager
def instrument(output, *, expected_method="count", extra=None):
    """Wrap a single frozen train() invocation; train() creates its own output."""
    from maxrl import train

    original = train.update_policy
    table = Path(output) / "step-length.jsonl"
    step = 0

    @wraps(original)
    def observe(model, optimizer, groups, method, score_batch):
        nonlocal step
        (settings,) = optimizer.param_groups
        if (method != expected_method or not isinstance(optimizer, torch.optim.SGD)
                or settings["momentum"] != 0 or settings["weight_decay"] != 0 or settings["maximize"]):
            raise ValueError("Count step-length measurements require the frozen plain SGD configuration")
        before = []

        @torch.no_grad()
        def snapshot(opt, args, kwargs):
            for param in settings["params"]:
                if param.grad is not None:
                    if param.dtype != torch.float32 or not param.is_contiguous():
                        raise ValueError("Expected contiguous FP32 master parameters")
                    before.append((param, param.detach().to(device="cpu", copy=True)))

        handle = optimizer.register_step_pre_hook(snapshot)
        try:
            result = original(model, optimizer, groups, method, score_batch)
        finally:
            handle.remove()
        summary, log_weights = result
        successful = sum(bool(row.reward) for group in groups for row in group)
        weights = summary["successful_weights"]
        if (weights is None) != (successful == 0):
            raise ValueError("Successful-weight diagnostics disagree with the number of rewarded responses")
        maximum = weights["max"] if successful else {}
        log_weight = maximum.get("log_weight")
        try:
            weight = math.exp(log_weight) if successful else None
        except OverflowError:
            weight = None
        lr = float(settings["lr"])
        row = dict(
            step=step + 1,
            learning_rate=lr,
            gradient_norm=summary["gradient_norm"],
            requested_displacement=lr * summary["gradient_norm"],
            realized_displacement=measured_length(before),
            successful_responses=successful,
            largest_successful_weight=weight,
            largest_successful_log_weight=log_weight,
        )
        if extra is not None:
            row.update(extra(groups, log_weights, method))
        with table.open("x" if step == 0 else "a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        step += 1
        return result

    with patch.object(train, "update_policy", observe):
        yield
