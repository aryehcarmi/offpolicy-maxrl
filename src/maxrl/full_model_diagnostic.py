"""Identify numerical differences in three saved discovery scores on the original GPU family."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import json
import os
from pathlib import Path

import numpy as np

from .data import digest
from .schema import Response


@contextmanager
def checkpoint_layers(model):
    """Keep eval mode, using the original no-grad decoder forward before full differentiation."""
    from torch.utils.checkpoint import checkpoint

    with ExitStack() as stack:
        for layer in model.model.layers:
            original = layer.forward
            def wrapped(*args, _original=original, **kwargs):
                return checkpoint(lambda *inputs: _original(*inputs, **kwargs), *args,
                                  use_reentrant=True, preserve_rng_state=False)
            layer.forward = wrapped
            stack.callback(delattr, layer, "forward")
        yield


def scores_for(model, rows, mode, *, backend=None):
    import torch
    from torch.nn.attention import sdpa_kernel
    from .diagnostics import score_rows
    from .model import sequence_logprobs

    scores, log_weights, kernels = [], [], []
    with ExitStack() as stack:
        if mode == "checkpoint_full":
            stack.enter_context(checkpoint_layers(model))
        if backend is not None:
            stack.enter_context(sdpa_kernel(backend))
        for i, row in enumerate(rows):
            profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if i == 0 else None
            with profiler if profiler else nullcontext():
                if mode == "original":
                    score, lw = score_rows(model, [row])
                    scores.append(score[0])
                    log_weights.append(lw[0])
                else:
                    model.requires_grad_(True)
                    model.zero_grad(set_to_none=True)
                    value = sequence_logprobs(model, [row])[0]
                    value.backward()
                    scores.append(model.model.norm.weight.grad.detach().float().cpu().numpy().copy())
                    sampler_lp = np.dot(np.asarray(row.sampler_logprobs, dtype=np.float64), row.response_mask)
                    log_weights.append(value.detach().item() - sampler_lp)
            if profiler:
                kernels = sorted({event.key for event in profiler.key_averages()
                                  if "attention" in event.key and "aten::" in event.key})
            model.zero_grad(set_to_none=True)
    return np.array(scores, dtype=np.float64), np.array(log_weights), kernels


def comparison(value, lw, other, other_lw):
    delta = value - other
    return {
        "relative_l2_per_row": (np.linalg.norm(delta, axis=1) / np.linalg.norm(other, axis=1)).tolist(),
        "max_absolute_coordinate_error_per_row": np.max(np.abs(delta), axis=1).tolist(),
        "log_weight_difference_per_row": (lw - other_lw).tolist(),
        "replay_gram": (value @ value.T).tolist(),
        "compared_gram": (other @ other.T).tolist(),
    }


def run(model, rows, archive, archive_lw):
    import torch
    from torch.nn.attention import SDPBackend
    from transformers import __version__ as transformers_version

    output = {
        "torch": str(torch.__version__), "transformers": transformers_version, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "torch_allow_tf32_cublas_override": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
    }
    variants = {}
    original, original_lw, kernels = scores_for(model, rows, "original")
    variants["original"] = {"against_archive": comparison(original, original_lw, archive, archive_lw),
                            "first_row_attention_ops": kernels}
    modes = [("full", None), ("checkpoint_full", None)]
    if next(model.parameters()).is_cuda:
        backends = {"cudnn": SDPBackend.CUDNN_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
                    "flash": SDPBackend.FLASH_ATTENTION, "math": SDPBackend.MATH}
        for name, backend in backends.items():
            if any(name in op for op in kernels):
                modes.append(("full_original_backend", backend))
                break
    for mode, backend in modes:
        try:
            values, lw, ops = scores_for(model, rows, mode, backend=backend)
        except RuntimeError as exc:
            if backend is None:
                raise
            variants[mode] = {"requested_backend": str(backend), "error": str(exc)}
            continue
        variants[mode] = {"against_archive": comparison(values, lw, archive, archive_lw),
                          "against_original": comparison(values, lw, original, original_lw),
                          "requested_backend": str(backend) if backend else None, "first_row_attention_ops": ops}
    output["variants"] = variants
    return output


def main():
    import torch
    import transformers
    from .model import load_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.pack / "diagnostic.json"
    pack = json.loads(source.read_text())
    cfg = json.loads((Path(__file__).resolve().parents[2] / "configs/main.json").read_text())
    if (pack["panel"] != "discovery" or len(pack["records"]) != 3 or pack["model"] != cfg["model"]
            or pack["revision"] != cfg["revision"] or torch.__version__.split("+")[0] != "2.8.0"
            or transformers.__version__ != "4.57.1"):
        raise ValueError("expected the pinned three-row discovery diagnostic")
    items = pack["records"]
    if [(item["pool"], item["puzzle"], item["draw"]) for item in items] != [
            ("candidate", 19, 5), ("candidate", 19, 6), ("reference", 0, 2)]:
        raise ValueError("unexpected diagnostic rows")
    rows = [Response(**item["row"]) for item in items]
    model, _ = load_policy(pack["model"], revision=pack["revision"], device="cuda", dtype="float32")
    result = run(model, rows, np.array([item["score"] for item in items], dtype=np.float64),
                 np.array([item["log_weight"] for item in items], dtype=np.float64))
    result.update(pack_sha256=digest(source), sample_ids=[row.sample_id for row in rows])
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
