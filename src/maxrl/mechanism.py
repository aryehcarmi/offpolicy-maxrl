"""Mechanism study, columns 1 and 2: does a per-puzzle availability correction help Count?

Every fixed choice used here is listed in docs/mechanism-study.md. The analysis
works on final-RMSNorm score vectors saved by ``maxrl.mechanism_collect``.
"""

import argparse
import csv
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data import digest
from .gradient_metrics import grouped_updates

GROUP = 8
PANELS = ("discovery", "confirmation")
POOLS = {"old_rate": 256, "target_rate": 256, "candidate": 512, "reference": 512}
PANEL_SIZE = 32
PUZZLES_PER_SHARD = 8
COLUMNS = ("column1", "column2")  # no drift, induced drift
RETENTION_LEVELS = (1.0, 0.5, 0.25)

SAMPLE_SEED = 62301
RETENTION_SEED = 62302
MASK_SEED = 62303
PERMUTATION_SEED = 62304
BOOTSTRAP_SEED = 62305
PERMUTATIONS = 20
BOOTSTRAPS = 1000
SAMPLING_MICROBATCH = 64
MAX_NEW_TOKENS = 377
CHECK_RTOL = 1e-12

BASE_METHODS = ("count", "snis", "uncorrected")
PRIMARY = (("count", "assigned"), ("shuffled", "assigned"))


def derived_seed(seed, *labels):
    """Same derivation as ``maxrl.rollout.stream_seed``, without importing torch."""
    key = json.dumps([seed, *labels], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63)


# ---------------------------------------------------------------- multipliers

def availability(p, n=GROUP):
    """a(p) = sum_{j=0}^{n-1} (1 - p)^j, so a(0) = n and a(1) = 1."""
    p = np.asarray(p, dtype=np.float64)
    if np.any((p < 0) | (p > 1)) or not np.all(np.isfinite(p)):
        raise ValueError("success probabilities must lie in [0, 1]")
    return np.sum((1 - p)[..., None] ** np.arange(n), axis=-1)


def multiplier(p_new, p_old, n=GROUP):
    """c = a(p_new) / a(p_old) turns Count's expected stale update into Fresh's."""
    return availability(p_new, n) / availability(p_old, n)


# ------------------------------------------------------- induced drift (col 2)

def retention_assignment(puzzles, panel, seed=RETENTION_SEED):
    """Map puzzle_id -> t_x in {1, 1/2, 1/4}, balanced within puzzle size.

    For each size stratum, in panel order, the three levels are dealt in a
    seeded random order and then shuffled across that stratum's puzzles.
    Level counts within a stratum differ by at most one.
    """
    rng = np.random.default_rng(derived_seed(seed, "retention", panel))
    result = {}
    for size in sorted({len(p.numbers) for p in puzzles}):
        stratum = [p for p in puzzles if len(p.numbers) == size]
        order = rng.permutation(len(RETENTION_LEVELS))
        dealt = [RETENTION_LEVELS[order[i % len(order)]] for i in range(len(stratum))]
        for puzzle, level in zip(stratum, rng.permutation(dealt)):
            result[puzzle.puzzle_id] = float(level)
    return {p.puzzle_id: result[p.puzzle_id] for p in puzzles}


def retention_mask(panel, pool, puzzle_id, t, draws, seed=MASK_SEED):
    """Keep draw i of this puzzle and pool when u_i < t, u from a fixed stream."""
    if pool not in ("old_rate", "candidate"):
        raise ValueError("only old_rate and candidate draws are masked")
    rng = np.random.default_rng(derived_seed(seed, "mask", panel, pool, puzzle_id))
    return rng.random(draws) < t


def permutations(puzzles, count=PERMUTATIONS, seed=PERMUTATION_SEED):
    rng = np.random.default_rng(derived_seed(seed, "shuffled", puzzles))
    return np.stack([rng.permutation(puzzles) for _ in range(count)])


# ------------------------------------------------------------------- inputs

@dataclass
class Pool:
    rewards: np.ndarray      # [puzzle, draw] uint8
    log_weights: np.ndarray  # [puzzle, draw] rescored minus recorded log probability
    scores: np.ndarray       # [puzzle, draw, dim]


@dataclass
class PanelData:
    panel: str
    puzzle_ids: list
    retention: dict          # puzzle_id -> t_x (used by column 2 only)
    pools: dict              # name -> Pool
    meta: dict = field(default_factory=dict)


@dataclass
class Prepared:
    """One panel and column, reduced to per-puzzle contributions and rate draws."""
    panel: str
    column: str
    puzzle_ids: list
    t: np.ndarray
    contributions: dict      # method -> [puzzle, batch, dim]
    reference: np.ndarray    # [puzzle, batch, dim] per-puzzle Fresh contributions
    old_success: np.ndarray  # [puzzle, draw] after the column's mask
    target_success: np.ndarray
    unmasked_old_success: np.ndarray
    candidate_success_counts: np.ndarray  # [puzzle, batch] K after the mask
    checks: dict


def _per_puzzle(rewards, log_weights, scores, puzzle_ids, methods):
    out = {m: [] for m in methods}
    for x, pid in enumerate(puzzle_ids):
        updates, _, failures = grouped_updates(rewards[x:x + 1], log_weights[x:x + 1],
                                               scores[x:x + 1].astype(np.float64), GROUP,
                                               [pid], methods)
        if failures:
            raise FloatingPointError(f"unrepresentable update: {failures}")
        for m in methods:
            out[m].append(updates[m])
    return {m: np.stack(v) for m, v in out.items()}


def _relative_gap(a, b):
    scale = np.maximum(np.abs(a), np.abs(b))
    gap = np.abs(a - b)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.where(scale > 0, gap / scale, 0.0)
    return float(rel.max()) if rel.size else 0.0


def prepare(data: PanelData, column: str) -> Prepared:
    if column not in COLUMNS:
        raise ValueError(f"unknown column {column}")
    ids = list(data.puzzle_ids)
    t = np.array([data.retention[p] for p in ids]) if column == "column2" else np.ones(len(ids))
    pools = data.pools

    def masked(name):
        r = pools[name].rewards.astype(bool)
        if column == "column1":
            return r
        keep = np.stack([retention_mask(data.panel, name, pid, tx, r.shape[1])
                         for pid, tx in zip(ids, t)])
        return r & keep

    old = masked("old_rate")
    cand = masked("candidate")
    # Column 1 uses importance weights of exactly one. In column 2 a kept
    # success has weight 1/t_x; failures (including dropped draws) are unused.
    cand_lw = np.where(cand, -np.log(t)[:, None], 0.0)
    contributions = _per_puzzle(cand.astype(np.uint8), cand_lw, pools["candidate"].scores,
                                ids, BASE_METHODS)
    ref_pool = pools["reference"]
    reference = _per_puzzle(ref_pool.rewards, np.zeros(ref_pool.rewards.shape),
                            ref_pool.scores, ids, ("fresh",))["fresh"]

    count, snis, unc = (contributions[m] for m in BASE_METHODS)
    checks = {}
    if column == "column1":
        checks["count_vs_uncorrected_max_relative_gap"] = _relative_gap(count, unc)
        checks["snis_vs_uncorrected_max_relative_gap"] = _relative_gap(snis, unc)
        checks["identical"] = bool(np.array_equal(count, unc) and np.array_equal(snis, unc))
        passed = max(checks["count_vs_uncorrected_max_relative_gap"],
                     checks["snis_vs_uncorrected_max_relative_gap"]) <= CHECK_RTOL
    else:
        checks["snis_vs_uncorrected_max_relative_gap"] = _relative_gap(snis, unc)
        checks["count_vs_uncorrected_over_t_max_relative_gap"] = _relative_gap(
            count, unc / t[:, None, None])
        passed = max(checks["snis_vs_uncorrected_max_relative_gap"],
                     checks["count_vs_uncorrected_over_t_max_relative_gap"]) <= CHECK_RTOL
    checks["passed"] = bool(passed)
    if not passed:
        raise ArithmeticError(f"{data.panel} {column} identity checks failed: {checks}")
    k = cand.reshape(len(ids), -1, GROUP).sum(-1)
    return Prepared(data.panel, column, ids, t, contributions, reference, old,
                    pools["target_rate"].rewards.astype(bool),
                    pools["old_rate"].rewards.astype(bool), k, checks)


# ----------------------------------------------------------------- methods

def rate_weights(old_success, target_success, unmasked_old_success, t, r, column):
    """Per-puzzle multipliers at the given (possibly resampled) rate pools."""
    p_old = old_success.mean(1)
    p_new = target_success.mean(1)
    weights = {
        "assigned": multiplier(p_new, p_old),
        "difficulty": availability(np.minimum(1.0, r * p_old)) / availability(p_old),
    }
    if column == "column2":
        p = np.concatenate([unmasked_old_success, target_success], axis=1).mean(1)
        weights["known_t"] = availability(p) / availability(t * p)
    return weights, p_old, p_new


def difficulty_ratio(prep: Prepared):
    old = prep.old_success.sum()
    if not old:
        raise ValueError("the discovery old_rate pool has no successes; r is undefined")
    return float(prep.target_success.sum() / old)


def method_names(column):
    names = [*BASE_METHODS, "assigned", "shuffled", "difficulty"]
    return names + ["known_t"] if column == "column2" else names


def batch_updates(prep: Prepared, weights, perms):
    """Return method -> [variant, batch, dim]; only ``shuffled`` has >1 variant."""
    P = len(prep.puzzle_ids)
    count = prep.contributions["count"]
    flat = count.reshape(P, -1)

    def combine(w):
        return (w @ flat).reshape(count.shape[1:]) / P

    out = {m: prep.contributions[m].mean(0)[None] for m in BASE_METHODS}
    out["assigned"] = combine(weights["assigned"])[None]
    out["shuffled"] = (weights["assigned"][perms] @ flat).reshape(len(perms), *count.shape[1:]) / P
    out["difficulty"] = combine(weights["difficulty"])[None]
    if "known_t" in weights:
        out["known_t"] = combine(weights["known_t"])[None]
    return out


def fit_scalar(variants, reference_mean):
    """Least squares s >= 0 for mean_b |s g_b - R|^2, pooled over variants."""
    num = float(np.einsum("vbd,d->", variants, reference_mean))
    den = float(np.einsum("vbd,vbd->", variants, variants))
    return max(0.0, num / den) if den > 0 else 0.0


def batch_error(variants, reference_mean, s):
    diff = s * variants - reference_mean
    return float(np.einsum("vbd,vbd->", diff, diff) / (variants.shape[0] * variants.shape[1]))


def mean_error_product(variants, ref_batches, s, cand_halves, ref_halves):
    """<e_even, e_odd>, e_h = s mean_h(g) - mean_h(reference); averaged over variants."""
    e = [s * variants[:, c].mean(1) - ref_batches[r].mean(0)
         for c, r in zip(cand_halves, ref_halves)]
    return float(np.mean(np.einsum("vd,vd->v", e[0], e[1])))


def halves(batches):
    idx = np.arange(batches)
    return idx[idx % 2 == 0], idx[idx % 2 == 1]


# ----------------------------------------------------------------- analysis

def outcomes(updates, ref_batches, scalars, cand_halves, ref_halves):
    R = ref_batches.mean(0)
    row = {}
    for m, g in updates.items():
        s = scalars[m]
        row[m] = {
            "batch_error_scaled": batch_error(g, R, s),
            "batch_error_unscaled": batch_error(g, R, 1.0),
            "mean_error_product_scaled": mean_error_product(g, ref_batches, s, cand_halves, ref_halves),
            "mean_error_product_unscaled": mean_error_product(g, ref_batches, 1.0, cand_halves,
                                                              ref_halves),
        }
    diffs = {}
    for a, b in PRIMARY:
        for key in row[a]:
            diffs[f"{a}_minus_{b}:{key}"] = row[a][key] - row[b][key]
    return row, diffs


def _interval(values):
    values = np.asarray(values)
    return {"estimate": float(values[0]),
            "ci95": np.quantile(values[1:], [0.025, 0.975]).tolist() if len(values) > 1 else None}


def analyze_column(prep: Prepared, *, frozen=None, bootstraps=BOOTSTRAPS, seed=BOOTSTRAP_SEED,
                   permutation_seed=PERMUTATION_SEED):
    """Analyze one panel and column. ``frozen`` holds discovery scalars and r."""
    P, B = len(prep.puzzle_ids), prep.reference.shape[1]
    if prep.contributions["count"].shape[1] != B:
        raise ValueError("candidate and reference pools need the same number of groups")
    perms = permutations(P, seed=permutation_seed)
    r = difficulty_ratio(prep) if frozen is None else frozen["r"]
    weights, p_old, p_new = rate_weights(prep.old_success, prep.target_success,
                                         prep.unmasked_old_success, prep.t, r, prep.column)
    updates = batch_updates(prep, weights, perms)
    ref_batches = prep.reference.mean(0)
    R = ref_batches.mean(0)
    if frozen is None:
        scalars = {m: fit_scalar(g, R) for m, g in updates.items()}
    else:
        scalars = dict(frozen["scalars"])
    ch, rh = halves(B), halves(B)
    point_rows, point_diffs = outcomes(updates, ref_batches, scalars, ch, rh)

    # Bootstrap. Candidate and reference batches are resampled independently
    # within their even and odd halves, shared across methods. Rate pools are
    # resampled within puzzle so the multipliers vary. Scalars and r are fixed.
    rng = np.random.default_rng(derived_seed(seed, "bootstrap", prep.panel, prep.column))
    D_old, D_new = prep.old_success.shape[1], prep.target_success.shape[1]
    rep_rows = {m: {k: [v] for k, v in vals.items()} for m, vals in point_rows.items()}
    rep_diffs = {k: [v] for k, v in point_diffs.items()}
    for _ in range(bootstraps):
        cand_idx = [rng.choice(h, len(h)) for h in ch]
        ref_idx = [rng.choice(h, len(h)) for h in rh]
        old_idx = rng.integers(0, D_old, (P, D_old))
        new_idx = rng.integers(0, D_new, (P, D_new))
        w, _, _ = rate_weights(np.take_along_axis(prep.old_success, old_idx, 1),
                               np.take_along_axis(prep.target_success, new_idx, 1),
                               np.take_along_axis(prep.unmasked_old_success, old_idx, 1),
                               prep.t, r, prep.column)
        up = batch_updates(prep, w, perms)
        order = np.concatenate(cand_idx)
        ref_order = np.concatenate(ref_idx)
        resampled = {m: g[:, order] for m, g in up.items()}
        half_c = (np.arange(len(cand_idx[0])), len(cand_idx[0]) + np.arange(len(cand_idx[1])))
        half_r = (np.arange(len(ref_idx[0])), len(ref_idx[0]) + np.arange(len(ref_idx[1])))
        rows, diffs = outcomes(resampled, ref_batches[ref_order], scalars, half_c, half_r)
        for m, vals in rows.items():
            for k, v in vals.items():
                rep_rows[m][k].append(v)
        for k, v in diffs.items():
            rep_diffs[k].append(v)

    loo = leave_one_out(prep, updates, weights, perms, scalars)
    return {
        "panel": prep.panel, "column": prep.column, "puzzles": P, "batches": B,
        "intervals_note": ("95% bootstrap percentile intervals, conditional on this panel "
                           "and the untrained checkpoint"),
        "bootstrap_replicates": bootstraps,
        "scalars": scalars, "r": r, "scalars_frozen_from_discovery": frozen is not None,
        "checks": prep.checks,
        "methods": {m: {k: _interval(v) for k, v in vals.items()} for m, vals in rep_rows.items()},
        "primary_differences": {k: _interval(v) for k, v in rep_diffs.items()},
        "leave_one_puzzle_out": loo,
        "puzzles_table": [
            {"puzzle_id": pid, "t": float(prep.t[x]), "p_old": float(p_old[x]),
             "p_new": float(p_new[x]), "assigned_multiplier": float(weights["assigned"][x]),
             "difficulty_multiplier": float(weights["difficulty"][x]),
             **({"known_t_multiplier": float(weights["known_t"][x])} if "known_t" in weights else {}),
             "mean_candidate_successes_per_group": float(prep.candidate_success_counts[x].mean())}
            for x, pid in enumerate(prep.puzzle_ids)],
    }


def leave_one_out(prep, updates, weights, perms, scalars):
    """Primary differences with one puzzle dropped from candidates and reference."""
    P = len(prep.puzzle_ids)
    count = prep.contributions["count"]
    w_by_method = {"count": np.ones(P), "assigned": weights["assigned"]}
    ch = halves(count.shape[1])
    rows = []
    for x, pid in enumerate(prep.puzzle_ids):
        ref = (prep.reference.sum(0) - prep.reference[x]) / (P - 1)
        dropped = {}
        for m in ("count", "assigned"):
            dropped[m] = ((P * updates[m] - w_by_method[m][x] * count[x][None]) / (P - 1))
        shuffled_w = weights["assigned"][perms][:, x]  # multiplier puzzle x held per permutation
        dropped["shuffled"] = (P * updates["shuffled"] - shuffled_w[:, None, None] * count[x][None]) / (P - 1)
        res, diffs = outcomes(dropped, ref, scalars, ch, ch)
        rows.append({"dropped_puzzle": pid, **{k: v for k, v in diffs.items() if "_scaled" in k}})
    return rows


# --------------------------------------------------------------- shard I/O

def load_panel_data(root, panel, retention_check=True):
    """Concatenate the 16 shards of one panel and verify their hashes."""
    from .data import Puzzle

    root = Path(root)
    pools, ids, puzzles, meta = {}, None, None, {"shards": {}}
    for pool, draws in POOLS.items():
        parts = {"rewards": [], "log_weights": [], "scores": []}
        pool_ids, pool_puzzles = [], []
        for chunk in range(PANEL_SIZE // PUZZLES_PER_SHARD):
            shard = root / "shards" / f"{panel}-{pool}-{chunk}"
            record = json.loads((shard / "shard.json").read_text())
            for name, expected in record["sha256"].items():
                if digest(shard / name) != expected:
                    raise ValueError(f"{shard / name} changed since collection")
            with np.load(shard / "scores.npz") as z:
                if z["rewards"].shape != (PUZZLES_PER_SHARD, draws):
                    raise ValueError(f"{shard} has the wrong shape")
                for k in parts:
                    parts[k].append(z[k])
            pool_ids += record["puzzle_ids"]
            pool_puzzles += [Puzzle(**p) for p in record["puzzles"]]
            meta["shards"][shard.name] = record["sha256"]
        if ids is None:
            ids, puzzles = pool_ids, pool_puzzles
        elif ids != pool_ids:
            raise ValueError(f"{pool} lists puzzles in a different order")
        pools[pool] = Pool(*(np.concatenate(parts[k]) for k in ("rewards", "log_weights", "scores")))
    retention = retention_assignment(puzzles, panel)
    frozen = root / "assignment.json"
    if retention_check and frozen.exists():
        saved = json.loads(frozen.read_text())[panel]
        if saved != retention:
            raise ValueError("retention assignment differs from the one frozen before collection")
    return PanelData(panel, ids, retention, pools, meta)


def rescoring_check(data: PanelData):
    """Rescored minus recorded log probabilities; all should be near zero (column 1)."""
    out = {}
    for name, pool in data.pools.items():
        lw = pool.log_weights
        out[name] = {"max_abs": float(np.abs(lw).max()),
                     "quantiles_0_1_50_99_100": np.quantile(lw, [0, .01, .5, .99, 1]).tolist(),
                     "beyond_0.01": int((np.abs(lw) > 0.01).sum()), "responses": int(lw.size)}
    return out


# --------------------------------------------------------------------- CLI

def _committed_predictions(path):
    """Return the hash of a predictions file that is committed and unmodified."""
    path = Path(path).resolve()
    if not path.is_file():
        raise SystemExit(f"confirmation needs committed predictions: {path} is missing")
    repo = path.parent
    try:
        subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", str(path)],
                       check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", str(path)],
                       check=True, capture_output=True)
    except subprocess.CalledProcessError:
        raise SystemExit(f"{path} must be committed and unmodified before confirmation")
    commit = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H", "--", str(path)],
                            check=True, capture_output=True, text=True).stdout.strip()
    return {"path": path.name, "sha256": digest(path), "commit": commit}


def _write_tables(dest, result):
    with (dest / "puzzles.csv").open("w", newline="") as f:
        rows = result["puzzles_table"]
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (dest / "leave-one-puzzle-out.csv").open("w", newline="") as f:
        rows = result["leave_one_puzzle_out"]
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(args):
    from .diagnostics import staged_directory

    frozen = None
    record = {"panel": args.panel}
    if args.panel == "confirmation":
        record["predictions"] = _committed_predictions(args.predictions)
        frozen = json.loads(Path(args.frozen).read_text())
        record["frozen_sha256"] = digest(Path(args.frozen))
    data = load_panel_data(args.root, args.panel)
    with staged_directory(args.out) as dest:
        summary = {**record, "rescoring_check": rescoring_check(data),
                   "retention": data.retention, "shards": data.meta["shards"], "columns": {}}
        frozen_out = {}
        for column in COLUMNS:
            prep = prepare(data, column)
            result = analyze_column(prep, frozen=None if frozen is None else frozen[column],
                                    bootstraps=args.bootstrap)
            summary["columns"][column] = result
            frozen_out[column] = {"scalars": result["scalars"], "r": result["r"]}
            (dest / column).mkdir()
            _write_tables(dest / column, result)
        (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        if args.panel == "discovery":
            (dest / "frozen.json").write_text(json.dumps(frozen_out, indent=2) + "\n")


def assignment_text(manifest):
    from .data import load_panel

    out = {panel: retention_assignment(load_panel(manifest, panel), panel) for panel in PANELS}
    return json.dumps(out, indent=2) + "\n"


def freeze_assignment(root, manifest):
    """Write <root>/assignment.json before any response exists; never change it."""
    path = Path(root) / "assignment.json"
    text = assignment_text(manifest)
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"{path} holds a different retention assignment")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    if (Path(root) / "shards").exists() and any((Path(root) / "shards").iterdir()):
        raise ValueError("responses exist but the retention assignment was never frozen")
    path.write_text(text)
    return path


def assignment(args):
    text = assignment_text(args.manifest)
    if args.out:
        path = Path(args.out)
        if path.exists() and path.read_text() != text:
            raise SystemExit(f"{path} already holds a different assignment")
        path.write_text(text)
    print(text, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    p = subs.add_parser("assignment", help="print (and freeze) the t_x assignment")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out")
    p = subs.add_parser("analyze")
    p.add_argument("--root", required=True, help="directory holding shards/")
    p.add_argument("--panel", choices=PANELS, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frozen", help="discovery frozen.json (confirmation only)")
    p.add_argument("--predictions", help="committed predictions.md (confirmation only)")
    p.add_argument("--bootstrap", type=int, default=BOOTSTRAPS)
    args = parser.parse_args()
    if args.stage == "analyze" and args.panel == "confirmation" and not (args.frozen and args.predictions):
        parser.error("confirmation needs --frozen and --predictions")
    {"assignment": assignment, "analyze": analyze}[args.stage](args)


if __name__ == "__main__":
    main()
