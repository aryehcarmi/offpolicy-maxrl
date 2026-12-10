"""Exercise CPU fixtures and check all frozen input schedules before dispatch."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from maxrl.lag_engine import RunManifest, apply_update
from maxrl.lag_runtime import Worker
from maxrl.lag_sort import exact_probability, label_tokens, sort_sequence_logprobs
from maxrl.mechanism import multiplier
from sort_worker import CALIBRATION, Design, refresh_sampler, verify_source

from types import SimpleNamespace


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.randn(7, 7, generator=torch.Generator().manual_seed(27)))

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.logits[input_ids], past_key_values=None)


class TinyTokenizer:
    def encode(self, text, **kwargs):
        return ["ABCDE".index(text) + 1]

    def decode(self, tokens):
        return "".join("~ABCDE^"[i] for i in tokens)

    def apply_chat_template(self, messages, **kwargs):
        return [6, 6]


def main():
    verify_source()
    tok = TinyTokenizer()
    torch.set_num_threads(1)
    with TemporaryDirectory() as name:
        root = Path(name)
        rates = root / "rates.json"
        rates.write_text(json.dumps(dict(C=1e-6, Fresh=1e-4, SNIS=1e-6)))
        inputs = {"calibration": str(CALIBRATION), "rates": str(rates)}
        for seed in (17, *range(201, 206)):
            frozen = Worker(RunManifest("sorting", "SNIS", seed, "8c2cf188909c1b0429e409076f506292b7038b09",
                            inputs, 1e-6 if seed == 17 else None), root, "cpu", None)
            new = Worker(Design(seed, "SNIS", 1e-4), root, "cpu", None)
            for worker in (frozen, new):
                worker.init_task()
                worker.identity = worker.parent_id = worker.sampler_id
            assert frozen.m.validation_steps == new.m.validation_steps
            assert new.training == frozen.training and new.validation == frozen.validation and new.test == frozen.test
            assert all((new.order[k] == frozen.order[k]).all() for k in new.order)
        # Recompute two real seeded groups from identical sampler policies.
        for worker in (frozen, new):
            worker.order[1] = worker.order[1][:2]
        policy, sampler = TinyPolicy(), TinyPolicy()
        a = frozen.batch(policy, tok, sampler, 1)
        b = new.batch(policy, tok, sampler, 1)
        assert a[:2] == b[:2] and all(spec == ("snis",1.) for spec in b[1])
        assert a[2]["puzzle_ids"] == b[2]["puzzle_ids"]
        exact = Worker(Design(201, "Oracle-own", 1e-4, refresh=16), root, "cpu", None)
        exact.init_task()
        exact.identity = exact.parent_id = exact.sampler_id
        exact.order[2] = exact.order[2][:2]
        with torch.no_grad():
            policy.logits[6, 2].add_(1.5)
        groups, specs, _, diag = exact.batch(policy, tok, sampler, 2)
        old = [exact_probability(sampler, tok, exact.training[i]) for i in exact.order[2]]
        cur = [exact_probability(policy, tok, exact.training[i]) for i in exact.order[2]]
        assert diag["applied_multipliers"] == list(multiplier(cur, old))
        assert any(abs(v-1) > .001 for v in diag["applied_multipliers"])
        choices = label_tokens(tok, exact.length)
        scorer = lambda model, rows: sort_sequence_logprobs(model, rows, choices)
        stats = apply_update(policy, groups, specs, exact.lr, scorer=scorer)
        assert stats["requested_displacement"] == exact.lr * stats["gradient_norm"] > 0
        assert not refresh_sampler(exact.m, policy, sampler, 16)
        assert refresh_sampler(exact.m, policy, sampler, 17)
        assert torch.equal(policy.logits, sampler.logits) and not sampler.logits.requires_grad
        exact.order[17] = exact.order[2]
        groups, _, _, diag = exact.batch(policy, tok, sampler, 17)
        assert diag["applied_multipliers"] == [1., 1.]
        assert diag["exact_old_rates"] == diag["exact_current_rates"]
        assert not refresh_sampler(exact.m, policy, sampler, 18)
    print("OK: 6 frozen schedules and panels, SNIS batch parity, exact own-rate update, refresh boundary.")


if __name__ == "__main__":
    main()
