import hashlib
import json

import numpy as np
import pytest

from maxrl.mechanism import multiplier
from scripts.lag_probe_repeatability import PuzzleGroup, candidate_counts, probe_counts, split_update, summarize


def group(index, k, old, current):
    return PuzzleGroup(101, 1, 97, str(index), k, old, current, float(multiplier(current / 16, old / 16)))


def test_deterministic_halves_and_matching_candidate_ids(tmp_path):
    groups = [group(1, 1, 16, 0), group(2, 1, 0, 16), group(3, 1, 0, 0), group(4, 0, 16, 16)]
    summary = summarize([groups], [split_update(groups)])
    assert summary["eligible_groups"] == 3
    assert summary["outside_share"] == pytest.approx(2 / 3)
    assert summary["both_zero_share"] == pytest.approx(1 / 3)
    assert summary["mean_within_update_log_correlation"] == pytest.approx(1)
    assert summary["covariance_variance_ratio"] == pytest.approx(1)

    # Each pool has eight successes in sixteen, so a half with above-average successes
    # forces its complementary half below average. There is no full-probe variance.
    tied = [group(i, 1, 8, 8) for i in range(32)]
    summary = summarize([tied], [split_update(tied)])
    assert summary["mean_within_update_log_correlation"] < -0.9
    assert summary["covariance_variance_ratio"] is None
    np.testing.assert_array_equal(split_update(tied)[0], split_update(tied)[0])
    with pytest.raises(ValueError, match="exact binary"):
        probe_counts([0.1], 1)

    # Response order in the raw shard does not control the join.
    rows = [dict(puzzle_id=pid, sample_id=f"{pid}-{i}", reward=int(i < limit), pool="p", checkpoint_id="c")
            for i in range(8) for pid, limit in (("b", 5), ("a", 1))]
    raw = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    (tmp_path / "rows.jsonl").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    info = {"pool": "p", "checkpoint_id": "c", "rows_sha256": digest}
    assert candidate_counts(tmp_path, info, ["a", "b"], digest) == {"a": 1, "b": 5}
    with pytest.raises(ValueError, match="puzzle groups"):
        candidate_counts(tmp_path, info, ["a", "c"], digest)
    with pytest.raises(ValueError, match="digest"):
        candidate_counts(tmp_path, info, ["a", "b"], "0" * 64)
