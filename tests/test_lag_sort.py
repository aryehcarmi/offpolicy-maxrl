import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from maxrl.lag_sort import (
    SIZES, SortPuzzle, choose_length, choose_rate, exact_probability, label_tokens, make_splits,
    sample_sort_puzzle, sort_sequence_logprobs,
)


class Tokenizer:
    def encode(self, text, add_special_tokens):
        return ["ABCDE".index(text) + 1]

    def decode(self, ids):
        return "".join("~ABCDE^"[i] for i in ids)

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return [6, 6]


class TransitionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transition = torch.nn.Parameter(torch.randn(7, 7, generator=torch.Generator().manual_seed(27)))

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.transition[input_ids], past_key_values=None)


def test_known_solutions_and_exhaustive_nonuniform_mass():
    model, tok = TransitionModel(), Tokenizer()
    puzzle = SortPuzzle((73, 21, 54, 36))
    assert puzzle.solutions == ("BDCA", "ACDB")
    labels = label_tokens(tok, 4)
    total = success = 0
    for path in itertools.permutations(labels):
        p, prev = 1., 6
        remaining = list(labels)
        for action in path:
            p *= model.transition[prev, remaining].double().softmax(0)[remaining.index(action)].item()
            prev = action
            remaining.remove(action)
        total += p
        if puzzle.verify(tok.decode(path)):
            success += p
    assert total == pytest.approx(1.)
    assert exact_probability(model, tok, puzzle) == pytest.approx(success, abs=1e-12)
    rows = sample_sort_puzzle(model, tok, puzzle, 16, checkpoint_id="base", pool="test", seed=10)
    scores = sort_sequence_logprobs(model, rows, labels)
    assert scores.requires_grad
    assert all(set(row.response_ids) == set(labels) and not any(row.eos_mask) for row in rows)
    assert all(row.reward == puzzle.verify(tok.decode(row.response_ids)) for row in rows)
    assert scores.tolist() == pytest.approx([sum(row.sampler_logprobs) for row in rows], abs=1e-11)
    scores.sum().backward()
    assert torch.isfinite(model.transition.grad).all()
    assert model.transition.grad.abs().sum() > 0


def test_puzzle_splits_are_deterministic_disjoint_by_number_set():
    splits = make_splits(3)
    assert {name: len(puzzles) for name, puzzles in splits.items()} == SIZES
    sets = [frozenset(p.numbers) for panel in splits.values() for p in panel]
    assert len(set(sets)) == len(sets)
    assert splits == make_splits(3)


def test_frozen_calibration_and_tuning_rules():
    assert choose_length({4: .25}) == (4, False)
    assert choose_length({4: .8}) == (4, False)
    assert choose_length({4: .1, 3: .4}) == (3, False)
    assert choose_length({4: .99, 5: .16}) == (5, True)
    assert choose_length({4: .875, 5: .125}) == (4, True)
    with pytest.raises(ValueError):
        choose_length({4: .9, 3: .3})
    all_rates = {rate: {16: .1, 24: .2, 32: .3} for rate in (1e-4, 1e-6, 1e-5)}
    assert choose_rate(all_rates) == 1e-6
    all_rates[1e-5][16] = .2
    assert choose_rate(all_rates) == 1e-5
    all_rates[1e-5][32] = math.nan
    with pytest.raises(ValueError):
        choose_rate(all_rates)
