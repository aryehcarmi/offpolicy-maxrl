from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from maxrl.data import Puzzle
from maxrl.lag_data import (
    bank_path, freeze_json, load_bank, prompt_schedule, select_final_panel, store_bank, stream_key,
)
from maxrl.schema import Response


def make_groups(count=8, pool="gradient"):
    return [[Response(str(i), [1, i], [3, 9], [-1., -.2], [1, 1], [0, 1], j % 2,
                      "count64", f"{pool}/{i}/{j}", pool) for j in range(count)] for i in range(32)]


def test_paired_candidate_hashes_and_tamper_detection(tmp_path):
    groups = make_groups()
    ids = [g[0].puzzle_id for g in groups]
    path = store_bank(tmp_path, "candidates", 101, 97, "count64", groups, origin="archived")
    common = json.loads((path / "bank.json").read_bytes())["rows_sha256"]
    for arm in ("C", "M-match", "S-match", "R2"):
        same = load_bank(tmp_path, "candidates", 101, 97, "count64", ids)
        assert same == groups, arm
        assert hashlib.sha256((path / "rows.jsonl").read_bytes()).hexdigest() == common
    with pytest.raises(ValueError, match="provenance"):
        load_bank(tmp_path, "candidates", 101, 97, "count96", ids)
    with pytest.raises(ValueError, match="provenance"):
        load_bank(tmp_path, "candidates", 101, 97, "count64", ids[::-1])
    store_bank(tmp_path, "candidates", 101, 97, "count64", groups, origin="archived")
    (path / "rows.jsonl").write_text("")
    with pytest.raises(ValueError, match="checksum"):
        load_bank(tmp_path, "candidates", 101, 97, "count64", ids)


def test_independent_streams_and_shapes(tmp_path):
    common = [stream_key(k, 101, 97, "x") for k in ("candidates", "old-probes", "test", "validation", "shuffles")]
    live = [stream_key("current-probes", 101, 97, "x", arm) for arm in ("M-match", "S-match")]
    assert len(set(common + live)) == 7
    with pytest.raises(ValueError):
        stream_key("current-probes", 101, 97, "x")
    with pytest.raises(ValueError):
        stream_key("old-probes", 101, 97, "x", "M-match")
    with pytest.raises(ValueError):
        store_bank(tmp_path, "old-probes", 101, 97, "count64", make_groups(), origin="test")
    groups = make_groups(16, "old")
    groups[4][3] = replace(groups[4][3], sample_id=groups[4][2].sample_id)
    with pytest.raises(ValueError):
        store_bank(tmp_path, "old-probes", 101, 97, "count64", groups, origin="test")


def test_panel_selection_matches_sha_order_and_prior_panels():
    puzzles = [Puzzle(str(i), [i] * (3+i%2), 12) for i in range(30)]
    poster = puzzles[:6]
    heldout = select_final_panel(puzzles, poster, ["9"])
    ids = {p.puzzle_id for p in heldout}
    assert not ids.intersection([p.puzzle_id for p in poster] + ["9"])
    for size in (3, 4):
        pool = [p for p in puzzles[6:] if len(p.numbers)==size and p.puzzle_id!="9"]
        pool.sort(key=lambda p: hashlib.sha256(("final-lag-window-v1|" + p.puzzle_id).encode()).hexdigest())
        assert [p for p in heldout if len(p.numbers)==size] == pool[:3]
    assert heldout == select_final_panel(puzzles[::-1], poster, ["9"])


def test_original_prompt_schedule_consumes_prefork_batches():
    train = list(range(60))
    full = dict(prompt_schedule(train, 103, 1, 128))
    assert list(prompt_schedule(train, 103, 97, 128)) == [(i, full[i]) for i in range(97, 129)]
    assert len(set(full[97])) == 32


def test_immutable_json_retries_and_rejects_conflicts(tmp_path):
    path = tmp_path / "nested" / "index.json"
    assert freeze_json(path, {"a":1}) == freeze_json(path, {"a":1})
    with pytest.raises(ValueError):
        freeze_json(path, {"a":2})


def test_publication_without_hardlinks(monkeypatch, tmp_path):
    import os
    monkeypatch.setattr(os, "link", lambda *args, **kw: (_ for _ in ()).throw(PermissionError()))
    path = freeze_json(tmp_path/"setup.json", {"seed":101})
    assert json.loads(path.read_text()) == {"seed":101}
    groups = make_groups()
    bank = store_bank(tmp_path, "candidates", 101, 97, "count64", groups, origin="archived")
    ids = [g[0].puzzle_id for g in groups]
    assert load_bank(tmp_path, "candidates", 101, 97, "count64", ids) == groups
    from dataclasses import asdict
    assert (bank/"rows.jsonl").read_text().splitlines()[0] == json.dumps(
        asdict(groups[0][0]), allow_nan=False, separators=(",",":"))
