"""Collection tests on synthetic discovery puzzles and two tiny offline policies."""
import json

import numpy as np
import pytest

from maxrl import genuine_lag_collect as gl
from maxrl.data import digest
from maxrl.schema import read_responses


def test_protocol_shards_and_streams():
    screen = [gl.Shard('screen', 'fresh', 'discovery', step, 'screen', chunk)
              for step in (*gl.OLD_STEPS, 64) for chunk in range(4)]
    assert len({s.path for s in screen}) == 20
    assert sum(8 * s.draws for s in screen) == 40960
    full = [gl.Shard('full', 'fresh', panel, step, pool, chunk)
            for panel in gl.PANELS for pool, step in [('old_rate', 48), ('candidate', 48),
                                                      ('target_rate', 64), ('reference', 64)]
            for chunk in range(4)]
    assert len({s.path for s in full}) == 32
    assert sum(8 * s.draws for s in full) == 98304
    streams = [s.seed('x') for s in screen + full if s.chunk == 0]
    assert len(set(streams)) == len(streams)
    for args in [('screen', 'fresh', 'confirmation', 0, 'screen', 0),
                 ('full', 'fresh', 'discovery', 64, 'candidate', 0),
                 ('full', 'fresh', 'discovery', 63, 'reference', 0),
                 ('fallback', 'fresh', 'discovery', 64, 'screen', 0),
                 ('fallback', 'count', 'discovery', 60, 'screen', 0),
                 ('screen', 'fresh', 'discovery', 64, 'screen', 4)]:
        with pytest.raises(ValueError):
            gl.Shard(*args)


@pytest.fixture
def options(tiny, tmp_path, monkeypatch):
    import torch
    from maxrl.model import load_policy
    puzzles = tmp_path / 'discovery.jsonl'
    puzzles.write_text(''.join(json.dumps({'puzzle_id': f'p{i}', 'numbers': [1, 2, 3],
                                          'target': i}) + '\n' for i in range(32)))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'version': 1, 'panels': {'discovery': {
        'file': puzzles.name, 'sha256': digest(puzzles), 'count': 32}}}))
    sampler, tokenizer = load_policy(tiny, device='cpu')
    target, _ = load_policy(tiny, device='cpu')
    with torch.no_grad():
        target.model.norm.weight.add_(0.4)
    monkeypatch.setattr(gl, 'SCREEN_DRAWS', 2)
    monkeypatch.setattr(gl, 'MAX_NEW_TOKENS', 4)
    monkeypatch.setitem(gl.POOLS, 'candidate', 2)
    monkeypatch.setitem(gl.POOLS, 'old_rate', 2)
    return dict(manifest=manifest, expected_manifest_sha256=digest(manifest), sampler=sampler,
                target=target, tokenizer=tokenizer, sampler_id='base@revision',
                target_id='fresh-101/step-000064', gpu=None, commit='abc')


def test_stale_replay_and_fallback_reuse(options, tmp_path):
    from maxrl.diagnostics import score_rows
    root = tmp_path / 'study'
    old = gl.Shard('screen', 'fresh', 'discovery', 0, 'screen', 1)
    record = gl.collect(root, old, **options)
    path = root / old.path
    rows = list(read_responses(path / 'responses.jsonl'))
    assert len(rows) == 16
    assert record['puzzle_ids'] == [f'p{i}' for i in range(8, 16)]
    with np.load(path / 'scores.npz') as scores:
        assert set(scores.files) == {'rewards', 'log_weights'}
        assert scores['log_weights'].shape == (8, 2)
        np.testing.assert_array_equal(scores['log_weights'].ravel(),
                                      score_rows(options['target'], rows)[1])
        assert np.abs(scores['log_weights']).max() > 1.e-4
    stat = {p.name: p.stat().st_mtime_ns for p in path.iterdir()}
    assert gl.collect(root, old, **options) is None
    assert {p.name: p.stat().st_mtime_ns for p in path.iterdir()} == stat
    with pytest.raises(ValueError, match='different inputs'):
        gl.collect(root, old, **{**options, 'target_id': 'wrong'})
    fallback = gl.Shard('fallback', 'count', 'discovery', 0, 'screen', 1)
    # Using the initial policy as an artificial second target yields different log weights.
    count_options = {**options, 'target': options['sampler'], 'sampler': None,
                     'target_id': 'count-101/step-000064'}
    result = gl.collect(root, fallback, **count_options, reuse_screen_shard=path)
    assert result['sha256']['responses.jsonl'] == record['sha256']['responses.jsonl']
    assert result['seeds'] == record['seeds'] and result['elapsed_seconds']['sampling'] == 0
    with np.load(root / fallback.path / 'scores.npz') as scores:
        assert np.abs(scores['log_weights']).max() < 1e-4
    with (path / 'responses.jsonl').open('a') as stream:
        stream.write(' ')
    with pytest.raises(ValueError, match='corrupt shard'):
        gl.collect(root, fallback, **count_options, reuse_screen_shard=path)


def test_target_self_gate_stops_at_first_bad_draw(options, tmp_path, monkeypatch):
    from maxrl import model
    shard = gl.Shard('screen', 'fresh', 'discovery', 64, 'screen', 0)
    matched = {**options, 'target': options['sampler'], 'target_id': options['sampler_id']}
    real = model.sequence_logprobs
    calls = []

    def perturbed(*args):
        calls.append(1)
        return real(*args) + 0.02

    monkeypatch.setattr(model, 'sequence_logprobs', perturbed)
    with pytest.raises(ValueError, match='self-rescore gate'):
        gl.collect(tmp_path, shard, **matched)
    assert len(calls) == 1
    assert not (tmp_path / shard.path).exists()
    assert list((tmp_path / shard.path.parent).iterdir()) == []
    monkeypatch.setattr(model, 'sequence_logprobs', real)
    gl.collect(tmp_path, shard, **matched)
    with np.load(tmp_path / shard.path / 'scores.npz') as scores:
        assert np.abs(scores['log_weights']).max() < 1e-4


def test_full_candidate_vectors_and_independent_rate_draws(options, tmp_path, monkeypatch):
    from maxrl import rollout
    from maxrl.diagnostics import score_rows
    monkeypatch.setattr(rollout, 'verify', lambda *args: True)
    candidate = gl.Shard('full', 'fresh', 'discovery', 48, 'candidate', 0)
    rate = gl.Shard('full', 'fresh', 'discovery', 48, 'old_rate', 0)
    gl.collect(tmp_path, candidate, **options)
    rate_meta = gl.collect(tmp_path, rate, **options)
    candidate_dir = tmp_path / candidate.path
    rows = list(read_responses(candidate_dir / 'responses.jsonl'))
    rate_rows = list(read_responses(tmp_path / rate.path / 'responses.jsonl'))
    assert not {r.sample_id for r in rows}.intersection(r.sample_id for r in rate_rows)
    assert 'successes' not in rate_meta
    with np.load(tmp_path / rate.path / 'scores.npz') as scores:
        assert scores.files == ['rewards']
    with np.load(candidate_dir / 'scores.npz') as scores:
        assert set(scores.files) == {'scores', 'log_weights', 'rewards'}
        exact, log_w = score_rows(options['target'], rows)
        np.testing.assert_array_equal(scores['log_weights'].ravel(), log_w)
        np.testing.assert_array_equal(scores['scores'].reshape(exact.shape), exact)
        assert np.linalg.norm(exact) > 0
