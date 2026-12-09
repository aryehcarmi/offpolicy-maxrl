"""Eight-probe split-half repeatability in completed Countdown assigned (M-match) runs."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from maxrl.lag_data import STUDY, bank_path
from maxrl.lag_engine import RunManifest
from maxrl.lag_ops_worker import write_json
from maxrl.mechanism import derived_seed, multiplier

SPLITS = 200
RANDOM_SEED = 623
SEEDS = range(101, 106)


@dataclass(frozen=True)
class PuzzleGroup:
    seed: int
    update: int
    batch_step: int
    puzzle_id: str
    candidate_successes: int
    old_successes: int
    current_successes: int
    saved_multiplier: float


def checked_json(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Collected file checksum mismatch: {path}")
    return json.loads(raw)


def candidate_counts(bank, info, puzzle_ids, expected_digest):
    """Validate a checksum-bound training shard and count binary rewards by puzzle ID."""
    if info["rows_sha256"] != expected_digest:
        raise ValueError(f"Candidate digest differs from the training step: {bank}")
    counts, successes = Counter(), Counter()
    draws = set()
    digest = hashlib.sha256()
    with (bank / "rows.jsonl").open("rb") as rows:
        for raw in rows:
            digest.update(raw)
            row = json.loads(raw)
            pid, draw, reward = row["puzzle_id"], row["sample_id"], row["reward"]
            if (draw in draws or reward not in (0, 1) or row["pool"] != info["pool"]
                    or row["checkpoint_id"] != info["checkpoint_id"]):
                raise ValueError(f"Invalid candidate observation: {bank}")
            draws.add(draw)
            counts[pid] += 1
            successes[pid] += int(reward)
    if digest.hexdigest() != expected_digest or counts != Counter({key: 8 for key in puzzle_ids}):
        raise ValueError(f"Invalid candidate shard or puzzle groups: {bank}")
    return successes


def probe_counts(rates, size):
    scaled = np.asarray(rates, dtype=float) * 16
    if (scaled.shape != (size,) or not np.isfinite(scaled).all()
            or not ((scaled >= 0) & (scaled <= 16) & (scaled == np.rint(scaled))).all()):
        raise ValueError("Expected exact binary success counts from 16 probes per puzzle")
    return scaled.astype(int)


def load_updates(root, seed):
    job = f"cd-{seed}-M-match"
    prefix = f"jobs/{job}"
    receipt = json.loads((root / "result-receipts" / f"{job}.json").read_bytes())

    def training_record(suffix):
        key = f"{prefix}/{suffix}"
        return checked_json(root / key, receipt["files"][key])

    manifest = RunManifest(**training_record("manifest.json"))
    completed = training_record("complete.json")
    if ((manifest.task, manifest.arm, manifest.seed) != ("countdown", "M-match", seed)
            or receipt["job"] != job or receipt["manifest_key"] != manifest.key
            or completed["manifest_key"] != manifest.key or completed["step"] != manifest.end):
        raise ValueError(f"Wrong run or incomplete endpoint: {job}")
    bank_receipt = json.loads((root / f"controller/local/{seed}/candidates.json").read_bytes())
    if bank_receipt["seed"] != seed or bank_receipt["kind"] != "candidates":
        raise ValueError(f"Wrong candidate collection for {job}")

    updates = []
    for step in range(1, manifest.end + 1):
        record = training_record(f"steps/{step:06}/metrics.json")
        idx = manifest.batch_step(step)
        ids = record["puzzle_ids"]
        if (record["manifest_key"] != manifest.key or (record["step"], record["batch_step"]) != (step, idx)
                or len(ids) != 32 or len(set(ids)) != 32
                or any(record[key] != step * 32 * 16 for key in ("old_probes", "current_probes"))):
            raise ValueError(f"Wrong training group or probe coverage at {job} update {step}")
        relative = bank_path("banks", "candidates", seed, idx)
        bank = root / "exports" / relative
        info = checked_json(bank / "bank.json", bank_receipt["files"][f"{relative}/bank.json"])
        if ((info["study"], info["version"], info["seed"], info["global_step"], info["role"], info["arm"])
                != (STUDY, 1, seed, idx, "candidates", None) or info["puzzle_ids"] != ids
                or bank_receipt["files"][f"{relative}/rows.jsonl"] != record["candidate_sha256"]):
            raise ValueError(f"Wrong candidate bank for {job} update {step}")
        successes = candidate_counts(bank, info, ids, record["candidate_sha256"])
        diag = record["diagnostics"]
        old = probe_counts(diag["old_rates"], len(ids))
        current = probe_counts(diag["current_rates"], len(ids))
        saved = np.array(diag["multipliers"], dtype=float)
        if (diag["assignment"] != list(range(len(ids))) or diag["applied_multipliers"] != diag["multipliers"]
                or saved.shape != (len(ids),)
                or not np.allclose(saved, multiplier(current / 16, old / 16), rtol=1e-12, atol=0)):
            raise ValueError(f"Saved multiplier differs from the assigned correction at {job} update {step}")
        updates.append([PuzzleGroup(seed, step, idx, pid, successes[pid], int(o), int(c), float(w))
                        for pid, o, c, w in zip(ids, old, current, saved, strict=True)])
    return updates


def split_update(groups):
    """Condition independently on each pool's observed total and retain complementary halves."""
    eligible = [row for row in groups if row.candidate_successes > 0]
    if len(eligible) < 2:
        return None
    old = np.array([row.old_successes for row in eligible])
    current = np.array([row.current_successes for row in eligible])
    saved = np.log([row.saved_multiplier for row in eligible])
    rng = np.random.default_rng(derived_seed(RANDOM_SEED, groups[0].seed, groups[0].update))
    shape = (SPLITS, len(eligible))
    old_a = rng.hypergeometric(old, 16 - old, 8, size=shape)
    current_a = rng.hypergeometric(current, 16 - current, 8, size=shape)
    a = np.log(multiplier(current_a / 8, old_a / 8))
    b = np.log(multiplier((current - current_a) / 8, (old - old_a) / 8))
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    cross = (a * b).sum(axis=1)
    scale = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    correlation = np.divide(cross, scale, out=np.full(SPLITS, np.nan), where=scale > 0)
    return correlation, cross / (len(eligible) - 1), float(np.var(saved, ddof=1))


def summarize(updates, splits):
    groups = [row for group in updates for row in group]
    eligible = [row for row in groups if row.candidate_successes > 0]
    if not eligible or not any(item is not None for item in splits):
        raise ValueError("No updates have at least two eligible puzzle groups")
    correlations, covariances, variances = zip(*(item for item in splits if item is not None))
    correlations = np.array(correlations)
    # Keep updates equally weighted in each split. Undefined correlations (constant halves)
    # are omitted from that draw's mean; covariance still includes those updates.
    defined = np.isfinite(correlations).sum(axis=0)
    correlation_by_split = np.divide(np.nansum(correlations, axis=0), defined,
                                     out=np.full(SPLITS, np.nan), where=defined > 0)
    low = sum(row.saved_multiplier < 0.8 for row in eligible)
    high = sum(row.saved_multiplier > 1.25 for row in eligible)
    zeros = sum(row.old_successes == row.current_successes == 0 for row in eligible)
    covariance, variance = float(np.mean(covariances)), float(np.mean(variances))
    return dict(updates=len(updates), puzzle_groups=len(groups), eligible_groups=len(eligible),
                below_0_8=low, above_1_25=high, outside_count=low + high, outside_share=(low + high) / len(eligible),
                both_zero_count=zeros, both_zero_share=zeros / len(eligible), updates_in_covariance=len(variances),
                defined_update_split_correlations=int(defined.sum()),
                mean_within_update_log_correlation=(float(np.nanmean(correlation_by_split))
                                                    if (defined > 0).any() else None),
                mean_within_update_log_covariance=covariance, mean_within_update_full_log_variance=variance,
                covariance_variance_ratio=covariance / variance if variance > 0 else None)


def analyze(root, out):
    pooled_updates, pooled_splits, per_seed, pending = [], [], {}, []
    for seed in SEEDS:
        if seed == 105 and not (root / "result-receipts/cd-105-M-match.json").is_file():
            pending.append(seed)
            continue
        updates = load_updates(root, seed)
        splits = [split_update(u) for u in updates]
        per_seed[seed] = summarize(updates, splits)
        pooled_updates.extend(updates)
        pooled_splits.extend(splits)
    result = dict(name="eight-probe split-half repeatability", task="Countdown", arm="M-match", splits=SPLITS,
                  rng_seed=RANDOM_SEED, pending_seeds=pending, per_seed=per_seed,
                  pooled=summarize(pooled_updates, pooled_splits),
                  method="Shares use puzzle groups with at least one success among eight training candidates. "
                         "Split each 16-probe pool independently into complementary halves of eight, conditional "
                         "on its observed successes. Recompute log[a(current)/a(old)] with a(p)=sum((1-p)^j, "
                         "j=0..7). Average Pearson correlations within updates, then across 200 random splits. "
                         "Divide the mean within-update sample covariance across updates and splits by the mean "
                         "within-update sample variance of the saved full-probe log multiplier. Each eligible "
                         "update has equal weight. Splits are Monte Carlo draws, not independent study replicates.")
    out.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=out, delete=False)
    path = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=list(PuzzleGroup.__dataclass_fields__))
            writer.writeheader()
            writer.writerows(asdict(row) for batch in pooled_updates for row in batch)
        path.replace(out / "groups.csv")
    finally:
        path.unlink(missing_ok=True)
    write_json(out / "summary.json", result)
    lines = ["# eight-probe split-half repeatability", "",
             "Countdown M-match, restricted to puzzle groups with at least one successful candidate.",
             "", "| Seed | Eligible groups | Multiplier < 0.8 | Multiplier > 1.25 | Either tail | Both probe pools zero | Within-update log correlation | Covariance / full log variance |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, stats in [*per_seed.items(), ("Pooled", result["pooled"])]:
        n = stats["eligible_groups"]
        shares = [stats[key] / n for key in ("below_0_8", "above_1_25", "outside_count", "both_zero_count")]
        estimates = [stats["mean_within_update_log_correlation"], stats["covariance_variance_ratio"]]
        columns = [str(name), str(n), *(f"{value:.2%}" for value in shares),
                   *("Undefined" if v is None else f"{v:.4f}" for v in estimates)]
        lines.append("| " + " | ".join(columns) + " |")
    if pending:
        lines.extend(["", "Awaiting completed assigned runs for seed " + ", ".join(map(str, pending)) + "."])
    lines.extend(["", result["method"], ""])
    with NamedTemporaryFile("w", dir=out, delete=False) as stream:
        summary_path = Path(stream.name)
        stream.write("\n".join(lines))
    summary_path.replace(out / "summary.md")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Collected lag-window artifacts")
    parser.add_argument("--out", type=Path, help="Defaults to analysis/repeatability under the artifact root")
    args = parser.parse_args()
    report = analyze(args.root, args.out or args.root / "analysis/repeatability")
    print(json.dumps({"pending": report["pending_seeds"], "pooled": report["pooled"]}, indent=2))
