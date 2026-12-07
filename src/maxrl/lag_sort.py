"""Short constrained number sorting with exact success probabilities.

Task adapted from Reasoning Gym number sorting (github.com/open-thought/reasoning-gym).
Only unused label tokens are legal. Generation stops after the final label.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import fmean
from time import monotonic

import torch

from .lag_data import MODEL_REVISION, freeze_json, stable_json
from .model import autocast_policy, load_policy
from .schema import Response

SEED = 62352
SIZES = {"train": 8192, "calibration": 128, "validation": 128, "test": 256}
LABELS = "ABCDE"
RATES = (1e-6, 1e-5, 1e-4)
ORACLE_LABEL = "privileged diagnostic information"


@dataclass(frozen=True)
class SortPuzzle:
    numbers: tuple[int, ...]

    def __post_init__(self):
        if (not 3 <= len(self.numbers) <= 5 or len(set(self.numbers)) != len(self.numbers)
                or any(type(v) is not int or not 10 <= v <= 99 for v in self.numbers)):
            raise ValueError("sorting requires three to five distinct two-digit integers")

    @property
    def puzzle_id(self):
        return "sort-" + "-".join(map(str, sorted(self.numbers)))

    @property
    def solutions(self):
        ascending = "".join(LABELS[i] for i in sorted(range(len(self.numbers)), key=self.numbers.__getitem__))
        return ascending, ascending[::-1]

    def verify(self, text):
        return text in self.solutions


def make_splits(length):
    if length not in (3, 4, 5):
        raise ValueError("unsupported sorting length")
    rng = random.Random(SEED)
    seen = set()
    result = {}
    for split, size in SIZES.items():
        puzzles = []
        while len(puzzles) < size:
            puzzle = SortPuzzle(tuple(rng.sample(range(10, 100), length)))
            if puzzle.puzzle_id not in seen:
                seen.add(puzzle.puzzle_id)
                puzzles.append(puzzle)
        result[split] = puzzles
    return result


def label_tokens(tokenizer, length):
    if length not in (3, 4, 5):
        raise ValueError("unsupported number of labels")
    labels = LABELS[:length]
    choices = [tokenizer.encode(s, add_special_tokens=False) for s in labels]
    if any(len(ids) != 1 or tokenizer.decode(ids) != s for s, ids in zip(labels, choices, strict=True)):
        raise ValueError("a sorting label does not encode to exactly one token")
    ids = [choice[0] for choice in choices]
    if len(set(ids)) != length:
        raise ValueError("sorting labels collide")
    return ids


def _prefix(tokenizer, puzzle, choices):
    pairs = ", ".join(f"{label}:{number}" for label, number in zip(LABELS, puzzle.numbers))
    message = ("List the labels in increasing or decreasing order of their numbers. "
               "Output each label exactly once with no spaces or explanation.\n" + pairs)
    ids = tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=True,
                                        add_generation_prompt=True, enable_thinking=False)
    prefix = tokenizer.decode(ids)
    for i, token in enumerate(choices):
        if tokenizer.decode([*ids, token]) != prefix + LABELS[i]:
            raise ValueError("label is not an exact single symbol at the generation boundary")
    return ids


def _log_distribution(logits, used):
    """Log mass under the exact finite-action softmax on unused labels."""
    return torch.log_softmax(logits.double().masked_fill(used, -torch.inf), dim=-1)


@torch.no_grad()
def sample_sort_puzzle(model, tokenizer, puzzle, n, *, checkpoint_id, pool, seed, microbatch=8):
    if n < 1 or microbatch < 1:
        raise ValueError("draw and microbatch sizes must be positive")
    model.eval()
    device = next(model.parameters()).device
    choices = label_tokens(tokenizer, len(puzzle.numbers))
    prefix = _prefix(tokenizer, puzzle, choices)
    choice_ids = torch.tensor(choices, dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for start in range(0, n, microbatch):
        size = min(microbatch, n - start)
        inputs = torch.tensor(prefix, device=device).expand(size, -1)
        used = torch.zeros((size, len(choices)), device=device, dtype=torch.bool)
        cache = None
        drawn, logps = [], []
        for _ in choices:
            with autocast_policy(model):
                out = model(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            log_mass = _log_distribution(out.logits[:, -1, choice_ids], used)
            draws = torch.multinomial(log_mass.exp(), 1, generator=gen)
            used.scatter_(1, draws, True)
            logps.append(log_mass.gather(1, draws).squeeze(1))
            drawn.append(draws[:, 0])
            inputs = choice_ids[draws]
        for j, (indices, logs) in enumerate(zip(torch.stack(drawn, 1).tolist(), torch.stack(logps, 1).tolist())):
            response = [choices[i] for i in indices]
            answer = "".join(LABELS[i] for i in indices)
            rows.append(Response(puzzle.puzzle_id, prefix, response, logs, [1]*len(choices),
                                 [0]*len(choices), int(puzzle.verify(answer)), checkpoint_id,
                                 f"{pool}/{puzzle.puzzle_id}/{seed}/{start+j}", pool))
    return rows


def _path_scores(model, prompts, paths, choices):
    if not paths or len(prompts) != len(paths):
        raise ValueError("provide one prompt per path")
    device = next(model.parameters()).device
    size = len(choices)
    positions = {token: i for i, token in enumerate(choices)}
    if len(positions) != size or any(len(path) != size or set(path) != set(choices) for path in paths):
        raise ValueError("a constrained path must be a permutation of the label tokens")
    offsets = torch.tensor([len(prefix) - 1 for prefix in prompts], device=device)
    if (offsets < 0).any().item():
        raise ValueError("missing prompt tokens")
    max_len = max(map(len, prompts)) + size - 1
    tokens = torch.zeros((len(paths), max_len), dtype=torch.long, device=device)
    attention = torch.zeros_like(tokens)
    for i, (prefix, path) in enumerate(zip(prompts, paths, strict=True)):
        sequence = [*prefix, *path[:-1]]
        tokens[i, :len(sequence)] = torch.tensor(sequence, device=device)
        attention[i, :len(sequence)] = 1
    model.eval()
    with autocast_policy(model):
        logits = model(input_ids=tokens, attention_mask=attention, use_cache=False).logits
    predictions = offsets[:, None] + torch.arange(size, device=device)[None, :]
    selected = logits[torch.arange(len(paths), device=device)[:, None], predictions][:, :, choices]
    actions = torch.tensor([[positions[token] for token in path] for path in paths], device=device)
    taken = torch.nn.functional.one_hot(actions, num_classes=size)
    used_before = (taken.cumsum(dim=1) - taken).bool()
    logs = _log_distribution(selected, used_before)
    return logs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(1)


def sort_sequence_logprobs(model, rows, label_ids):
    if any(0 in row.response_mask or any(row.eos_mask) for row in rows):
        raise ValueError("sorting rows must contain exactly the emitted labels")
    return _path_scores(model, [r.prompt_ids for r in rows], [r.response_ids for r in rows], label_ids)


@torch.no_grad()
def exact_probability(model, tokenizer, puzzle):
    choices = label_tokens(tokenizer, len(puzzle.numbers))
    prefix = _prefix(tokenizer, puzzle, choices)
    paths = [[choices[LABELS.index(label)] for label in solution] for solution in puzzle.solutions]
    p = _path_scores(model, [prefix, prefix], paths, choices).exp().sum().item()
    if not math.isfinite(p) or not 0 <= p <= 1 + 1e-12:
        raise FloatingPointError("invalid exact sorting success probability")
    return min(p, 1.0)


def choose_length(means):
    initial = means[4]
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in means.values()):
        raise ValueError("invalid calibration probability")
    other = 3 if initial < .25 else 5 if initial > .8 else None
    if set(means) != ({4, other} if other is not None else {4}):
        raise ValueError("incorrect calibration length(s) for the frozen rule")
    if other is None:
        return 4, False
    if .25 <= means[other] <= .8:
        return other, False
    return min(means, key=lambda length: (abs(means[length] - .5), length)), True


def choose_rate(curves):
    by_rate = {float(rate): {int(k): v for k, v in curve.items()} for rate, curve in curves.items()}
    if set(by_rate) != set(RATES):
        raise ValueError("incomplete or unexpected sorting tuning grid")
    def score(rate):
        values = [by_rate[rate][step] for step in (16, 24, 32)]
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in values):
            raise ValueError("invalid exact validation accuracy")
        return fmean(values)
    return min(by_rate, key=lambda rate: (-score(rate), rate))


def split_hashes(splits):
    return {name: hashlib.sha256(stable_json([p.numbers for p in panel])).hexdigest()
            for name, panel in splits.items()}


def read_calibration(path):
    record = json.loads(Path(path).read_bytes())
    panels = {}
    means = {}
    for key, rows in record["calibration"].items():
        length = int(key)
        panels[length] = make_splits(length)
        expected = [p.puzzle_id for p in panels[length]["calibration"]]
        if ([r["puzzle_id"] for r in rows] != expected
                or any(not math.isfinite(r["p"]) or not 0 <= r["p"] <= 1 for r in rows)):
            raise ValueError("invalid calibration puzzles or probabilities")
        means[length] = fmean(r["p"] for r in rows)
    length, flag = choose_length(means)
    if (record["length"], record["floor_or_ceiling"], record["revision"], record["seed"],
            record["split_sha256"]) != (length, flag, MODEL_REVISION, SEED, split_hashes(panels[length])):
        raise ValueError("invalid saved sorting calibration")
    return record


def calibrate(out, device):
    out = Path(out)
    if out.exists():
        read_calibration(out)
        return out
    model, tokenizer = load_policy("Qwen/Qwen3-0.6B", device=device, dtype="float32", revision=MODEL_REVISION)
    start = monotonic()
    curves = {}
    means = {}
    length = 4
    while True:
        split = make_splits(length)
        values = [{"puzzle_id": p.puzzle_id, "p": exact_probability(model, tokenizer, p)}
                  for p in split["calibration"]]
        curves[length] = values
        means[length] = fmean(x["p"] for x in values)
        if length != 4 or .25 <= means[4] <= .8:
            break
        length = 3 if means[4] < .25 else 5
    length, flag = choose_length(means)
    hashes = split_hashes(make_splits(length))
    return freeze_json(out, {"length": length, "floor_or_ceiling": flag, "revision": MODEL_REVISION,
                             "seed": SEED, "calibration": curves, "split_sha256": hashes,
                             "label_ids": label_tokens(tokenizer, length), "seconds": monotonic()-start})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--out", required=True, type=Path)
    c.add_argument("--device", default="cuda")
    select = sub.add_parser("select-rates")
    select.add_argument("--curves", required=True, type=Path)
    select.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.command == "calibrate":
        print(calibrate(args.out, args.device))
    else:
        curves = json.loads(args.curves.read_bytes())
        if set(curves) != {"C","Fresh","SNIS"}:
            raise ValueError("expected three independently tuned methods")
        print(freeze_json(args.out, {arm: choose_rate(curve) for arm, curve in curves.items()}))


if __name__ == "__main__":
    main()
