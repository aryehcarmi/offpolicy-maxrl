"""Compare Gram-derived geometry with direct differentiation of every method's loss."""

import numpy as np
import pytest

from maxrl import full_model_vectors as fv
from maxrl.estimators import coefficients
from maxrl.mechanism import GROUP, permutations, rate_weights, retention_mask
from maxrl.schema import Response


def _group(pid, tag, rewards, rng):
    rows = []
    prompt = [3, 4, 4 + int(pid[1:])]
    for draw, reward in enumerate(rewards):
        ids = rng.integers(3, 8, size=3).tolist() + [1]
        rows.append(Response(puzzle_id=pid, prompt_ids=prompt,
                             response_ids=ids, response_mask=[1] * len(ids),
                             eos_mask=[0, 0, 0, 1], sampler_logprobs=[-1.0] * len(ids),
                             reward=int(reward), checkpoint_id="tiny",
                             pool=tag, sample_id=f"{tag}/{pid}/{draw}"))
    return rows


def test_full_model_shortcut_against_direct_gradients(tiny, tmp_path):
    import torch
    from maxrl.diagnostics import score_rows
    from maxrl.full_model_panel import check_rms
    from maxrl.model import load_policy, sequence_logprobs

    rng = np.random.default_rng(713)
    model, _ = load_policy(tiny, device="cpu", dtype="float32")
    layout = fv.parameter_layout(model)
    parameters = tuple(model.parameters())
    param_count = sum(p.numel() for p in parameters)
    assert layout[0][1] == 0 and layout[-1][2] == param_count
    assert all(a[2] == b[1] for a, b in zip(layout, layout[1:]))
    assert fv.parameter_sets("model.layers.0.self_attn.q_norm.weight") == ("all", "attention")
    assert fv.parameter_sets("model.layers.0.input_layernorm.weight") == ("all",)
    subset = {}
    for kind in ("all", "attention", "mlp", "final_rmsnorm"):
        subset[kind] = np.concatenate([np.arange(a, b) for name, a, b in layout
                                       if kind in fv.parameter_sets(name)])
    assert len(subset["all"]) == param_count
    assert len(subset["final_rmsnorm"]) == model.model.norm.weight.numel()

    t = np.array([1., .5, .25, .5])
    puzzles = [f"p{i}" for i in range(len(t))]
    candidate, saved_final, basis = [], [], []
    for x, pid in enumerate(puzzles):
        # The last puzzle supplies an empty candidate group.
        rewards = [1, 1, 1, 1, 0, 1, 1, 0] if x != 3 else [0] * GROUP
        group = _group(pid, "candidate", rewards, rng)
        mask = retention_mask("discovery", "candidate", pid, t[x], GROUP)
        kept = [r for r, keep in zip(group, mask, strict=True) if keep and r.reward]
        candidate.append(kept)
        path = tmp_path / f"p{x}.bin"
        fv.write_puzzle_vector(model, kept, path)
        basis.append(np.fromfile(path, dtype=np.float32).astype(np.float64))
        scores = score_rows(model, kept)[0] if kept else None
        saved_final.append(scores.mean(0, dtype=np.float64) if kept else
                           np.zeros(model.model.norm.weight.numel()))
    assert not candidate[-1] and np.count_nonzero(basis[-1]) == 0
    assert all(candidate[:3])
    saved_final = np.stack(saved_final)

    # Each of two reference halves has one group per puzzle, including empty groups.
    references, saved_references = [], []
    for half in range(2):
        groups = []
        for x, pid in enumerate(puzzles):
            success = np.arange(GROUP) < (x + half) % 4
            group = _group(pid, f"reference{half}", success, rng)
            groups.append([r for r in group if r.reward])
        path = tmp_path / f"reference{half}.bin"
        fv.write_reference_vector(model, groups, path)
        basis.append(np.fromfile(path, dtype=np.float32).astype(np.float64))
        references.append(groups)
        saved_references.append(np.mean([score_rows(model, rows)[0].mean(0, dtype=np.float64) if rows else
                                         np.zeros(saved_final.shape[-1]) for rows in groups], axis=0))

    basis = np.stack(basis)  # I per-puzzle candidate gradients, then the reference halves.
    gram = {kind: basis[:, ix] @ basis[:, ix].T for kind, ix in subset.items()}
    saved_vectors = np.vstack([saved_final, np.mean(saved_references, axis=0)])
    replayed_vectors = np.vstack([basis[:-2, subset["final_rmsnorm"]],
                                  basis[-2:, subset["final_rmsnorm"]].mean(0)])
    check = check_rms(replayed_vectors @ replayed_vectors.T, saved_vectors @ saved_vectors.T,
                      "tiny full-model candidate puzzles and R")
    assert check["passed"] and check["inner_products"] == len(saved_vectors) ** 2

    # Differentiate a complete prompt-balanced objective without using the per-puzzle vectors.
    model.requires_grad_(True)
    def direct_gradient(objective):
        grads = torch.autograd.grad(objective, parameters, retain_graph=True)
        return torch.cat([p.detach().flatten() for p in grads]).double().numpy()

    direct_ref = []
    for groups in references:
        rows = [r for group in groups for r in group]
        a = [1 / (len(puzzles) * len(group)) for group in groups for _ in group]
        scores = sequence_logprobs(model, rows)
        direct_ref.append(direct_gradient(scores @ scores.new_tensor(a)))
    reference = np.mean(direct_ref, axis=0)
    for kind, ix in subset.items():
        direct_vectors = np.stack([r[ix] for r in direct_ref])
        check_rms(gram[kind][-2:, -2:], direct_vectors @ direct_vectors.T, "tiny reference halves")

    # The same masks, positional permutations and rate-weight formulas used in column 2.
    old = rng.random((len(t), 256)) < .3
    target = rng.random(old.shape) < .5
    unmasked = old | (rng.random(old.shape) < .13)
    rate, _, _ = rate_weights(old, target, unmasked, t, 1.36, "column2")
    modes = {"uncorrected": [np.ones_like(t)], "snis": [np.ones_like(t)],
             "count": [np.ones_like(t)], "assigned": [rate["assigned"]],
             "shuffled": [rate["assigned"][p] for p in permutations(len(t))],
             "difficulty": [rate["difficulty"]], "known_t": [rate["known_t"]]}
    assert len(modes["shuffled"]) == 20
    candidate_logp = sequence_logprobs(model, [r for kept in candidate for r in kept])
    for i, (method, multipliers) in enumerate(modes.items()):
        base = method if method in ("count", "snis", "uncorrected") else "count"
        for s in (1., .075 + .01 * i):
            for multiplier in multipliers:
                by_response = []
                for x, kept in enumerate(candidate):
                    k = len(kept)
                    # Direct detached response weights, divided by successes and puzzle count.
                    success = np.arange(GROUP) < k
                    coeff = coefficients(base, np.full(GROUP, -np.log(t[x])), success)
                    by_response.extend(s * multiplier[x] * coeff[:k] / (len(t) * max(k, 1)))
                actual = direct_gradient(candidate_logp @ candidate_logp.new_tensor(by_response))
                # Column 2: SNIS=Uncorrected. All other methods start with Count=Uncorrected/t.
                puzzle_weights = multiplier if base in ("snis", "uncorrected") else multiplier / t
                a = np.r_[s * puzzle_weights / len(t), 0., 0.]
                b = np.r_[np.zeros(len(t)), .5, .5]
                for kind, ix in subset.items():
                    G = gram[kind]
                    diff = actual[ix] - reference[ix]
                    predicted = [a @ G @ a, a @ G @ b, (a - b) @ G @ (a - b)]
                    direct = [actual[ix] @ actual[ix], actual[ix] @ reference[ix], diff @ diff]
                    norm_product = np.linalg.norm(actual[ix]) * np.linalg.norm(reference[ix])
                    check_rms(predicted, direct, f"{kind} {method} scale={s}",
                              saved_norm_products=[direct[0], norm_product, direct[2]])


def test_full_model_vector_input_errors(tiny, tmp_path):
    from maxrl.model import load_policy
    model, _ = load_policy(tiny, device="cpu")
    path = tmp_path / "invalid.bin"
    with pytest.raises(ValueError, match="at least one group"):
        fv.write_reference_vector(model, [], path)
    row = _group("p0", "candidate", [0], np.random.default_rng(23))[0]
    with pytest.raises(ValueError, match="kept successes"):
        fv.write_puzzle_vector(model, [row], path)
    assert not path.exists()
