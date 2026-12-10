import json
import math
from types import SimpleNamespace

import torch

from maxrl import train
from tools.exploratory_count.diagnostics import instrument


def test_measures_original_fp32_step_and_persists_partial_run(tmp_path, monkeypatch):
    def accumulate(model, groups, method, score_batch):
        rows = groups[0]
        successes = [row.log_weight for row in rows if row.reward]
        if successes:
            model.weight.grad = torch.tensor([[3.0, 4.0]])
        return {"gradient_norm": 5.0 if successes else 0.0,
                "successful_weights": train.summarize_weights(successes)}, [row.log_weight for row in rows]

    monkeypatch.setattr(train, "accumulate_gradient", accumulate)
    original = train.update_policy
    rates = 2e-6
    success = [[SimpleNamespace(reward=1, log_weight=math.log(7)), SimpleNamespace(reward=0, log_weight=90.)]]
    no_success = [[SimpleNamespace(reward=0, log_weight=90.)]]
    actual, baseline = torch.nn.Linear(2, 1, bias=False), torch.nn.Linear(2, 1, bias=False)
    initial = torch.tensor([[1.0, 16777216.0]])
    for m in (actual, baseline):
        m.weight.data.copy_(initial)
    actual_sgd = torch.optim.SGD(actual.parameters(), lr=rates)
    baseline_sgd = torch.optim.SGD(baseline.parameters(), lr=rates)
    expected = original(baseline, baseline_sgd, success, "count", 1)
    rng = torch.get_rng_state().clone()
    out = tmp_path / "output"
    with instrument(out):
        assert not out.exists()
        out.mkdir()
        assert train.update_policy(actual, actual_sgd, success, "count", 1) == expected
        first = json.loads((out / "step-length.jsonl").read_text())
        displacement = float(torch.linalg.vector_norm(baseline.weight.detach().double() - initial.double()))
        assert torch.equal(actual.weight, baseline.weight)
        assert first["realized_displacement"] == displacement
        assert first["requested_displacement"] == rates * 5 and displacement != rates * 5
        assert math.isclose(first["largest_successful_weight"], 7.0)
        assert first["largest_successful_log_weight"] == math.log(7) and first["successful_responses"] == 1
        train.update_policy(actual, actual_sgd, no_success, "count", 1)
        records = [json.loads(line) for line in (out / "step-length.jsonl").read_text().splitlines()]
        assert [r["step"] for r in records] == [1, 2]
        assert records[1]["successful_responses"] == records[1]["realized_displacement"] == 0
        assert records[1]["largest_successful_weight"] is records[1]["largest_successful_log_weight"] is None
    assert train.update_policy is original and torch.equal(rng, torch.get_rng_state())
