"""Full Qwen score gradients for the fixed column-2 batch comparison.

Candidate rows passed here are already masked. Each vector is the *ascent*
gradient of mean response log probability among a puzzle's kept successes.
An empty group contributes zero. Scratch vectors use unique model parameters in
named-parameter order, each stored as contiguous native float32.
"""

from pathlib import Path
import tempfile

from .full_gradients import aggregate, store_gradient
from .mechanism import GROUP


def parameter_sets(name):
    """Attention includes q/k norms inside self_attn. Tied tensors occur once."""
    if name == "model.norm.weight":
        return ("all", "final_rmsnorm")
    if ".self_attn." in name:
        return ("all", "attention")
    if ".mlp." in name:
        return ("all", "mlp")
    return ("all",)


def parameter_layout(model):
    """Half-open element offsets for the exact binary layout of store_gradient."""
    spans = []
    start = 0
    sets_found = set()
    for name, parameter in model.named_parameters(remove_duplicate=True):
        stop = start + parameter.numel()
        spans.append((name, start, stop))
        sets_found.update(parameter_sets(name))
        start = stop
    if sets_found != {"all", "final_rmsnorm", "attention", "mlp"}:
        raise ValueError("Qwen final RMSNorm, attention and MLP parameters are required")
    return spans


def _write_vector(model, groups, path, microbatch):
    """Average over groups first, keeping empty groups in the outer denominator."""
    import torch

    groups = list(groups)
    if not groups:
        raise ValueError("at least one group is required")
    if getattr(model, "_maxrl_dtype", "float32") != "float32" or any(
            p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("expected the float32 score-replay model")
    terms = []
    for kept in groups:
        if not kept:
            continue
        puzzle_id = kept[0].puzzle_id
        if (len(kept) > GROUP or any(row.reward != 1 or row.puzzle_id != puzzle_id for row in kept)
                or len({row.sample_id for row in kept}) != len(kept)):
            raise ValueError("expected only distinct kept successes of one eight-draw puzzle group")
        coeff = 1.0 / (len(groups) * len(kept))
        terms.extend((row, coeff) for row in kept)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "gradient"
        try:
            # aggregate uses masked sequence_logprobs, the teacher forcing used by score_rows.
            # A microbatch of one reproduces its per-response numerical execution.
            aggregate(model, terms, microbatch)
            store_gradient(staged, model)
            staged.replace(path)
        finally:
            model.zero_grad(set_to_none=True)


def write_puzzle_vector(model, rows, path, *, microbatch=1):
    """Write a single puzzle's Uncorrected group gradient without the panel's 1/P."""
    _write_vector(model, [list(rows)], path, microbatch)


def write_reference_vector(model, groups, path, *, microbatch=1):
    """Write the Fresh mean over all supplied reference batches and puzzles.

    Supply one list of unmasked successes per (batch, puzzle) including empty
    lists. This also computes a split-half reference by supplying its four batches.
    """
    _write_vector(model, groups, path, microbatch)
