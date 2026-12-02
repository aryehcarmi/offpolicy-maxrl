"""Discovery-only drift, overlap and selection from the saved screening shards."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import digest, load_panel
from .mechanism import GROUP, PANEL_SIZE, PUZZLES_PER_SHARD, availability
from .mechanism_collect import CHUNKS, pinned_manifest_sha256
from .prompts import prompt_metadata

DRAWS = 256


def drift(old, new):
    """Compare across-puzzle sample covariance with a shared-rate null."""
    def split_contrast(pool):
        return np.log(availability(pool.reshape(PANEL_SIZE, 2, DRAWS // 2).mean(-1)))

    halves = split_contrast(new) - split_contrast(old)
    covariance = float(np.cov(halves.T)[0, 1])
    pooled = (old.sum(1) + new.sum(1)) / (2 * DRAWS)
    rng = np.random.default_rng(62312)
    rates = rng.binomial(128, pooled, size=(2000, 2, 2, PANEL_SIZE)) / 128
    log_a = np.log(availability(rates))
    u = log_a[:, 1] - log_a[:, 0]
    centered = u - u.mean(-1, keepdims=True)
    null = (centered[:, 0] * centered[:, 1]).sum(-1) / (PANEL_SIZE - 1)
    cutoff = float(np.quantile(null, .95))
    return covariance, cutoff, covariance > max(.0025, cutoff)


def overlap_interval(weighted_old, direct):
    rng = np.random.default_rng(62313)
    p, n = direct.shape
    difference = []
    for _ in range(1000):
        old_idx = rng.integers(n, size=(p, n))
        new_idx = rng.integers(n, size=(p, n))
        difference.append(np.take_along_axis(weighted_old, old_idx, 1).mean()
                          - np.take_along_axis(direct, new_idx, 1).mean())
    return np.quantile(difference, [.025, .975]).tolist()


def lag_statistics(old, new, log_w, puzzle_ids):
    if (old.shape != (PANEL_SIZE, DRAWS) or new.shape != old.shape or log_w.shape != old.shape
            or len(set(puzzle_ids)) != PANEL_SIZE or not np.isfinite(log_w).all()
            or not np.isin(old, [0, 1]).all() or not np.isin(new, [0, 1]).all()):
        raise ValueError('invalid discovery screen arrays')
    old = old.astype(np.float64)
    new = new.astype(np.float64)
    covariance, null95, drift_pass = drift(old, new)
    successes = old.astype(bool)
    k = old.sum(1)
    rw = np.zeros_like(log_w, dtype=np.float64)
    with np.errstate(over='raise', invalid='raise'):
        rw[successes] = np.exp(log_w[successes])
    # Common per-puzzle scaling cancels in ESS and the largest share.
    relative = np.zeros_like(rw)
    for x in np.flatnonzero(k):
        s = successes[x]
        relative[x, s] = np.exp(log_w[x, s] - np.max(log_w[x, s]))
    z = relative.sum(1)
    ess = np.divide(z**2, (relative**2).sum(1), out=np.zeros_like(z), where=k > 0)
    frac = np.divide(ess, k, out=np.zeros_like(z), where=k > 0)
    largest = np.divide(relative.max(1), z, out=np.zeros_like(z), where=k > 0)
    usable = (k > 0) & (ess >= 16) & (frac >= .25)
    groups = new.reshape(PANEL_SIZE, -1, GROUP).any(-1).sum(1)
    coverage = float(groups[usable].sum() / groups.sum()) if groups.sum() else None
    interval = overlap_interval(rw, new)
    overlap_pass = coverage is not None and coverage >= .8 and interval[0] >= -.03 and interval[1] <= .03
    gap = rw.mean(1) - new.mean(1)
    all_relative = np.exp(log_w - log_w.max(axis=1, keepdims=True))
    within_all_share = 1 / all_relative.sum(1)
    pooled_all_share = 1 / np.exp(log_w - log_w.max()).sum()
    point = dict(max_within_puzzle_all_weight_share=float(within_all_share.max()),
                 max_pooled_all_weight_share=float(pooled_all_share), sampler_pass1=float(old.mean()), target_pass1=float(new.mean()),
                 drift_covariance=covariance, drift_null95=null95, drift_pass=drift_pass,
                 k0_puzzles=int((k == 0).sum()), usable_puzzles=int(usable.sum()),
                 covered_target_groups=int(groups[usable].sum()), nonempty_target_groups=int(groups.sum()),
                 covered_fraction=coverage, weighted_minus_direct=float(gap.mean()),
                 overlap_ci95=interval, overlap_pass=bool(overlap_pass),
                 max_within_puzzle_success_weight_share=float(largest.max()) if k.any() else None,
                 max_pooled_success_weight_share=float(rw.max() / rw.sum()) if rw.sum() else None,
                 mean_r_w_minus_one=float((rw - old).mean()),
                 direct_pass1_change=float((new - old).mean()))
    rows = [dict(puzzle_id=pid, sampler_successes=int(k[x]), sampler_pass1=float(old[x].mean()),
                 target_pass1=float(new[x].mean()), weighted_stale_rate=float(rw[x].mean()),
                 weighted_minus_direct=float(gap[x]), ess=float(ess[x]), ess_over_k=float(frac[x]),
                 largest_success_weight_share=float(largest[x]) if k[x] else None,
                 largest_all_weight_share=float(within_all_share[x]),
                 target_nonempty_groups=int(groups[x]), usable=bool(usable[x]))
            for x, pid in enumerate(puzzle_ids)]
    return point, rows


def read_step(root, trajectory, step, ids, manifest_sha):
    stage = 'screen' if trajectory == 'fresh' else 'fallback'
    rewards, weights, target_ids = [], [], set()
    for chunk in range(CHUNKS):
        shard = root / stage / trajectory / 'discovery' / f'step-{step:06d}' / 'screen' / f'chunk-{chunk}'
        record = json.loads((shard / 'shard.json').read_text())
        expect = dict(stage=stage, trajectory=trajectory, panel='discovery', sampler_step=step,
                      pool='screen', chunk=chunk, target_step=64, sample_seed=62311,
                      training_seed=101, dtype='float32', temperature=1, max_new_tokens=377,
                      generation_microbatch=64, draws_per_puzzle=DRAWS, prompt=prompt_metadata(),
                      puzzle_ids=ids[chunk*PUZZLES_PER_SHARD:(chunk+1)*PUZZLES_PER_SHARD],
                      manifest_sha256=manifest_sha)
        if any(record.get(key) != value for key, value in expect.items()):
            raise ValueError(f'screen shard metadata mismatch at {shard}')
        if record['sha256']['scores.npz'] != digest(shard / 'scores.npz'):
            raise ValueError(f'screen shard digest mismatch at {shard}')
        target_ids.add(record['target_checkpoint_id'])
        with np.load(shard / 'scores.npz', allow_pickle=False) as arr:
            if set(arr.files) != {'rewards', 'log_weights'} or any(
                    arr[name].shape != (PUZZLES_PER_SHARD, DRAWS) for name in arr.files):
                raise ValueError(f'wrong screen array contents at {shard}')
            rewards.append(arr['rewards'])
            weights.append(arr['log_weights'])
    if len(target_ids) != 1:
        raise ValueError('mixed targets in screen shards')
    return np.concatenate(rewards), np.concatenate(weights), target_ids.pop()


def screen(root, manifest, trajectory):
    manifest_sha = digest(manifest)
    if manifest_sha != pinned_manifest_sha256():
        raise ValueError('manifest differs from pinned split')
    ids = [p.puzzle_id for p in load_panel(manifest, 'discovery')]
    target, self_lw, target_id = read_step(root, trajectory, 64, ids, manifest_sha)
    if not np.isfinite(self_lw).all() or np.max(np.abs(self_lw)) > .01:
        raise ValueError('target self-rescore stop')
    lags = [1, 4, 16, 64] if trajectory == 'fresh' else [64]
    points, puzzles = [], []
    for lag in lags:
        old, lw, target_match = read_step(root, trajectory, 64-lag, ids, manifest_sha)
        if target_match != target_id:
            raise ValueError('sampler pool scored at a different target')
        point, rows = lag_statistics(old, target, lw, ids)
        points.append(dict(lag=lag, **point))
        puzzles.extend(dict(lag=lag, **row) for row in rows)
    passed = [p['lag'] for p in points if p['drift_pass'] and p['overlap_pass']]
    return dict(trajectory=trajectory, target_checkpoint_id=target_id, panel='discovery',
                max_abs_self_log_weight=float(np.abs(self_lw).max()),
                lags=points, selected_lag=max(passed, default=None)), puzzles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--trajectory', choices=['fresh', 'count'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    summary, rows = screen(args.root, args.manifest, args.trajectory)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'screen.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    with (args.out / 'screen-by-puzzle.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
