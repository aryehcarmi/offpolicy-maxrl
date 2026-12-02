"""Full-parameter geometry of the eight prescribed column-2 replay batches."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from . import mechanism as mech
from .data import digest, load_panel
from .diagnostics import staged_directory
from .full_model_vectors import parameter_layout, parameter_sets, write_puzzle_vector, write_reference_vector
from .schema import Response, read_responses

BATCHES = (0, 9, 18, 27, 36, 45, 54, 63)
SETS = ("final_rmsnorm", "all", "attention", "mlp")
RMS_SCALED_TOL = 1e-3
BLOCK = 131072
REPO = Path(__file__).resolve().parents[2]


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def method_weights(t, multipliers):
    """Coefficients of uncorrected puzzle vectors, including the panel average."""
    t = np.asarray(t, dtype=np.float64)
    p = len(t)
    if np.any(t <= 0) or np.any(t > 1):
        raise ValueError("invalid retention probabilities")
    count = (1 / t / p)[None, :]
    unc = np.full((1, p), 1 / p)
    return {
        "count": count, "snis": unc, "uncorrected": unc,
        "assigned": count * multipliers["assigned"],
        "shuffled": count * multipliers["assigned"][mech.permutations(p)],
        "difficulty": count * multipliers["difficulty"],
        "known_t": count * multipliers["known_t"],
    }


def pack_panel(root, raw_root, panel, manifest, frozen_path, out):
    """Verify the collected shards. Pack only kept successes of the fixed groups."""
    source = json.loads((REPO / "results/mechanism" / panel / "summary.json").read_text())
    frozen = json.loads(frozen_path.read_text())["column2"]
    original = source["columns"]["column2"]
    if frozen["scalars"] != original["scalars"] or frozen["r"] != original["r"]:
        raise ValueError("supplied scalars or difficulty ratio differ from the published freeze")
    if panel == "confirmation" and digest(frozen_path) != source["frozen_sha256"]:
        raise ValueError("supplied frozen file differs from the confirmation provenance")
    cfg = json.loads((REPO / "configs/main.json").read_text())
    checkpoint = f"{cfg['model']}@{cfg['revision']}"
    data = mech.load_panel_data(root, panel)
    puzzles = load_panel(manifest, panel)
    ids = [p.puzzle_id for p in puzzles]
    if data.puzzle_ids != ids or data.retention != source["retention"] or data.meta["shards"] != source["shards"]:
        raise ValueError("panel puzzle IDs, retention assignments, or shard digests differ from the published study")
    if json.loads((root / "assignment.json").read_text())[panel] != data.retention:
        raise ValueError("incorrect frozen retention assignment")
    prep = mech.prepare(data, "column2")
    multipliers, _, _ = mech.rate_weights(prep.old_success, prep.target_success,
                                           prep.unmasked_old_success, prep.t, frozen["r"], "column2")
    weights = method_weights(prep.t, multipliers)
    direct = mech.batch_updates(prep, multipliers, mech.permutations(len(ids)))
    unc = prep.contributions["uncorrected"][:, BATCHES, :].transpose(1, 0, 2)
    ref = prep.reference[:, BATCHES, :].mean(axis=0)
    for name, w in weights.items():
        if not np.allclose(np.einsum("vp,bpd->vbd", w, unc), direct[name][:, BATCHES, :],
                           rtol=5e-13, atol=1e-14):
            raise ArithmeticError(f"{name} coefficients disagree with mechanism.batch_updates")

    counts = {}
    with staged_directory(out) as dest, (dest / "successes.jsonl").open("w") as stream:
        for pool in ("candidate", "reference"):
            rewards = data.pools[pool].rewards.astype(bool)
            keep = np.ones_like(rewards)
            if pool == "candidate":
                keep = np.stack([mech.retention_mask(panel, pool, pid, t, mech.POOLS[pool])
                                 for pid, t in zip(ids, prep.t, strict=True)])
            expected = (rewards & keep).reshape(len(ids), -1, mech.GROUP)[:, BATCHES, :].sum(2).T
            actual = np.zeros_like(expected)
            for chunk in range(len(ids) // mech.PUZZLES_PER_SHARD):
                shard = f"{panel}-{pool}-{chunk}"
                directory = root / "shards" / shard
                meta = json.loads((directory / "shard.json").read_text())
                if (meta["checkpoint_id"] != checkpoint or meta["manifest_sha256"] != digest(manifest)
                        or meta["panel"] != panel or meta["pool"] != pool or meta["chunk"] != chunk
                        or meta["sample_seed"] != mech.SAMPLE_SEED or meta["dtype"] != "float32"):
                    raise ValueError(f"wrong source identities in {shard}")
                path = raw_root / "shards" / shard / "responses.jsonl"
                if digest(path) != source["shards"][shard]["responses.jsonl"]:
                    raise ValueError(f"raw shard digest mismatch: {shard}")
                total = 0
                for i, row in enumerate(read_responses(path)):
                    local, draw = divmod(i, mech.POOLS[pool])
                    x = chunk * mech.PUZZLES_PER_SHARD + local
                    pid = ids[x]
                    seed = mech.derived_seed(mech.SAMPLE_SEED, "mechanism", panel, pool, pid)
                    pool_id = f"{checkpoint}/mechanism/{panel}/{pool}"
                    if (row.sample_id != f"{pool_id}/{pid}/{seed}/{draw}" or row.checkpoint_id != checkpoint
                            or row.pool != pool_id or row.puzzle_id != pid or row.reward != rewards[x, draw]):
                        raise ValueError(f"saved draw identity/reward differs at {shard} row {i}")
                    total += 1
                    batch = draw // mech.GROUP
                    if batch in BATCHES and row.reward and keep[x, draw]:
                        actual[BATCHES.index(batch), x] += 1
                        item = {"pool": pool, "batch": batch, "puzzle": x, "row": vars(row)}
                        stream.write(json.dumps(item, separators=(",", ":")) + "\n")
                if total != mech.PUZZLES_PER_SHARD * mech.POOLS[pool]:
                    raise ValueError(f"incomplete response shard {shard}")
            if not np.array_equal(actual, expected):
                raise ArithmeticError("packed responses do not reproduce the selected group counts")
            counts[pool] = actual
        stream.flush()
        np.savez(dest / "rms.npz", candidate=unc, reference=ref)
        meta = {
            "panel": panel, "batches": list(BATCHES), "puzzle_ids": ids,
            "model": cfg["model"], "revision": cfg["revision"], "manifest_sha256": digest(manifest),
            "frozen_sha256": digest(frozen_path), "assignment_sha256": digest(root / "assignment.json"),
            "source_shards": source["shards"], "scalars": frozen["scalars"], "r": frozen["r"],
            "weights": {name: w.tolist() for name, w in weights.items()},
            "n_successes": {k: v.sum(1).tolist() for k, v in counts.items()},
            "n_nonempty": {k: (v > 0).sum(1).tolist() for k, v in counts.items()},
            "group_successes": {k: v.tolist() for k, v in counts.items()},
            "files": {f: digest(dest / f) for f in ("successes.jsonl", "rms.npz")},
        }
        _write_json(dest / "pack.json", meta)


def moments(gram, weights, scales):
    """Variant-wise squared norms, alignment and losses against the final Gram row."""
    out = {}
    for name, w in weights.items():
        norm2 = np.einsum("vp,pq,vq->v", w, gram[:-1, :-1], w)
        dot = w @ gram[:-1, -1]
        scale = scales[name]
        raw = norm2 - 2 * dot + gram[-1, -1]
        scaled = scale**2 * norm2 - 2 * scale * dot + gram[-1, -1]
        out[name] = {"norm2": norm2, "dot": dot, "raw": raw, "scaled": scaled}
    return out


def _cosines(dot, norm_product):
    dot, norm_product = np.broadcast_arrays(dot, norm_product)
    if np.any(norm_product <= 0):
        return None
    values = dot / np.sqrt(norm_product)
    if np.any(np.abs(values) > 1 + 1e-10):
        raise ArithmeticError("cosine outside its mathematical range")
    return float(np.clip(values, -1, 1).mean())


def summarize_set(batch_grams, mean_gram, split_gram, weights, scales, batch_ids):
    """Average losses over batches and permutations. Average cosines only after the eight-batch means."""
    batches = [moments(gram, weights, scales) for gram in batch_grams]
    means = moments(mean_gram, weights, scales)
    ref_norm2 = float(mean_gram[-1, -1])
    uncorrected = np.mean([v["uncorrected"]["raw"] for v in batches])
    methods = {}
    for name in weights:
        raw = float(np.mean([v[name]["raw"] for v in batches]))
        per_batch = []
        for b, vals in zip(batch_ids, batches, strict=True):
            v = vals[name]
            per_batch.append({
                "batch": int(b), "gradient_norm2": float(v["norm2"].mean()),
                "gradient_norm": float(np.sqrt(v["norm2"]).mean()),
                "gradient_dot_reference": float(v["dot"].mean()),
                "raw_error": float(v["raw"].mean()), "scaled_error": float(v["scaled"].mean()),
            })
        methods[name] = {
            "raw_batch_error": raw, "scaled_batch_error": float(np.mean([v[name]["scaled"] for v in batches])),
            "raw_over_uncorrected": raw / float(uncorrected) if uncorrected > 0 else None,
            "cosine_of_mean": _cosines(means[name]["dot"], means[name]["norm2"] * ref_norm2),
            "per_batch": per_batch,
        }
    return {
        "reference_norm2": ref_norm2,
        "reference_split_half_cosine": _cosines(split_gram[0, 1], split_gram[0, 0] * split_gram[1, 1]),
        "methods": methods,
    }


def subset_grams(paths, layout):
    """Accumulate each physical parameter block once into all its relevant Gram matrices."""
    arrays = [np.memmap(path, mode="r", dtype=np.float32) for path in paths]
    if any(a.size != layout[-1][2] for a in arrays):
        raise ValueError("gradient files do not match parameter layout")
    result = {key: np.zeros((len(paths), len(paths)), dtype=np.float64) for key in SETS}
    for name, lo, hi in layout:
        subsets = parameter_sets(name)
        for start in range(lo, hi, BLOCK):
            stop = min(hi, start + BLOCK)
            block = np.array([a[start:stop] for a in arrays], dtype=np.float64)
            gram = block @ block.T
            for key in subsets:
                result[key] += gram
    if any(not np.isfinite(g).all() for g in result.values()):
        raise FloatingPointError("nonfinite gradient inner product")
    return result


def check_rms(actual, expected, label, *, saved_norm_products=None, enforce=True, vector_ids=None):
    """Scale each dot error by the product of its two saved-vector norms."""
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{label}: nonfinite or incompatible RMSNorm Gram matrices")
    norms = None
    if saved_norm_products is None:
        if expected.ndim != 2 or expected.shape[0] != expected.shape[1] or np.any(expected.diagonal() < 0):
            raise ValueError(f"{label}: expected a square saved Gram matrix with nonnegative diagonal")
        norms = np.sqrt(expected.diagonal())
        saved_norm_products = np.outer(norms, norms)
    scale = np.asarray(saved_norm_products, dtype=np.float64)
    if scale.shape != expected.shape or np.any(scale < 0) or not np.isfinite(scale).all():
        raise ValueError(f"{label}: invalid saved norm products")
    delta = np.abs(actual - expected)
    zero_mismatch = (scale == 0) & (delta != 0)
    scaled = np.divide(delta, scale, out=np.zeros_like(delta), where=scale != 0)
    scaled[zero_mismatch] = np.inf
    ij = np.unravel_index(np.argmax(scaled), scaled.shape)
    worst = float(scaled[ij])
    passed = bool(np.all(delta <= RMS_SCALED_TOL * scale))
    if enforce and not passed:
        pair = tuple(vector_ids[i] for i in ij) if vector_ids is not None else tuple(map(int, ij))
        raise ArithmeticError(f"{label}: RMSNorm inner product {pair}, replay={actual[ij]:.14g}, "
                              f"saved={expected[ij]:.14g}, saved norm product={scale[ij]:.14g}, "
                              f"scaled error={worst:.9g}, tolerance={RMS_SCALED_TOL}")
    record = {"check": label, "enforced": enforce, "passed": passed,
              "max_scaled_error": worst if np.isfinite(worst) else None,
              "zero_bound_mismatches": int(zero_mismatch.sum()), "max_absolute_error": float(delta.max()),
              "worst_entry": list(map(int, ij)), "inner_products": int(actual.size),
              "worst_replay_dot": float(actual[ij]), "worst_saved_dot": float(expected[ij]),
              "worst_absolute_error": float(delta[ij])}
    if norms is not None:
        record.update(worst_saved_norm_a=float(norms[ij[0]]), worst_saved_norm_b=float(norms[ij[1]]))
    return record


def _linear_combination(paths, coeffs, output):
    """Form a full-model vector in bounded memory, accumulating each block in FP64."""
    with output.open("xb") as f:
        inp = [np.memmap(p, mode="r", dtype=np.float32) for p in paths]
        if len(inp) != len(coeffs) or any(a.size != inp[0].size for a in inp):
            raise ValueError("misaligned full-model vectors")
        for start in range(0, inp[0].size, BLOCK):
            sl = slice(start, start + BLOCK)
            block = np.zeros(inp[0][sl].shape, dtype=np.float64)
            for a, c in zip(inp, coeffs):
                block += c * a[sl].astype(np.float64)
            block.astype(np.float32).tofile(f)


def _read_pack(path):
    meta = json.loads((path / "pack.json").read_text())
    if meta["batches"] != list(BATCHES) or any(digest(path / k) != h for k, h in meta["files"].items()):
        raise ValueError("packed inputs or selected batches have changed")
    groups = defaultdict(list)
    with (path / "successes.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            groups[r["pool"], r["batch"], r["puzzle"]].append(Response(**r["row"]))
    for pool, expected in meta["group_successes"].items():
        for i, b in enumerate(BATCHES):
            for x, k in enumerate(expected[i]):
                if len(groups[pool, b, x]) != k:
                    raise ValueError(f"incorrect success count in packed {pool}/{b}/{x}")
    with np.load(path / "rms.npz") as f:
        rms = {name: f[name] for name in f.files}
    return meta, groups, rms


def _model_and_layout(meta):
    from .model import load_policy

    model, _ = load_policy(meta["model"], revision=meta["revision"], dtype="float32", device="cuda")
    return model, parameter_layout(model)


def _write_candidates(model, groups, batch, n, scratch):
    dest = scratch / f"candidate-{batch}"
    dest.mkdir()
    paths = {}
    for x in range(n):
        rows = groups["candidate", batch, x]
        if rows:
            paths[x] = dest / f"puzzle-{x}.f32"
            write_puzzle_vector(model, rows, paths[x])
    return paths


def _reference_groups(groups, batches, n):
    return [groups["reference", b, x] for b in batches for x in range(n)]


def _update_running_sums(paths, scratch):
    """Keep one cross-batch sum per puzzle. An absent file is a true zero."""
    dest = scratch / "sums"
    dest.mkdir(exist_ok=True)
    for x, path in paths.items():
        source = np.memmap(path, mode="r", dtype=np.float32)
        summed = dest / f"puzzle-{x}.f32"
        fresh = not summed.exists()
        value = np.memmap(summed, mode="w+" if fresh else "r+", dtype=np.float32, shape=source.shape)
        for start in range(0, value.size, BLOCK):
            sl = slice(start, start + BLOCK)
            if fresh:
                value[sl] = source[sl]
            else:
                value[sl] += source[sl]
        value.flush()
        del source, value


def _expanded_grams(paths, reference, layout, n, divisor=1):
    """Scatter the nonempty puzzle rows back to their panel positions; R is last."""
    keys = [*paths, n]
    small = subset_grams([*paths.values(), reference], layout)
    result = {}
    for s, g in small.items():
        g[:-1] /= divisor
        g[:, :-1] /= divisor
        full = np.zeros((n + 1, n + 1), dtype=np.float64)
        full[np.ix_(keys, keys)] = g
        result[s] = full
    return result


def _saved_gram(scores, reference):
    vectors = np.vstack((scores, reference))
    return vectors @ vectors.T


def _validate_basis_and_updates(grams, saved, weights, label, *, enforce=True, vector_ids=None):
    # The required comparisons are between puzzle vectors and R within each batch.
    # Derived methods (including the shuffled variants) are additional diagnostics.
    actual = grams["final_rmsnorm"]
    checks = [check_rms(actual, saved, label, enforce=enforce, vector_ids=vector_ids)]
    for name, w in weights.items():
        def dot_and_norm(g):
            return np.stack([w @ g[:-1, -1], np.einsum("vp,pq,vq->v", w, g[:-1, :-1], w)])
        expected = dot_and_norm(saved)
        saved_squared_norms = np.maximum(expected[1], 0.0)
        scale = np.stack([np.sqrt(saved_squared_norms) * np.sqrt(saved[-1, -1]), saved_squared_norms])
        checks.append(check_rms(dot_and_norm(actual), expected, f"{label}.{name}",
                                saved_norm_products=scale, enforce=False))
    return checks


def _pilot_rms_checks(grams, saved, weights, *, puzzle_ids=None):
    """Validate the candidate products that are defined before the eight-batch R exists."""
    actual = grams["final_rmsnorm"]
    candidate, saved_candidate = actual[:-1, :-1], saved[:-1, :-1]
    checks = [check_rms(candidate, saved_candidate, "pilot candidate", vector_ids=puzzle_ids)]
    for name, w in weights.items():
        norm = np.einsum("vp,pq,vq->v", w, candidate, w)
        saved_norm = np.einsum("vp,pq,vq->v", w, saved_candidate, w)
        checks.append(check_rms(norm, saved_norm, f"pilot {name} squared norm",
                                saved_norm_products=np.maximum(saved_norm, 0.0), enforce=False))
    # The final entry is the single reference batch's self-product. A method's
    # dot with this temporary reference is its weights times the puzzle entries.
    temporary_reference = {"replay": actual[:, -1].tolist(), "saved": saved[:, -1].tolist()}
    return checks, temporary_reference


def _batch_rms_validation(batch_checks, vector_ids):
    """Report the worst unordered pair across the eight complete per-batch Gram matrices."""
    size = len(vector_ids)
    if list(batch_checks) != list(BATCHES) or any(
            not c["enforced"] or not c["passed"] or c["inner_products"] != size**2
            for c in batch_checks.values()):
        raise ValueError("RMSNorm validation requires the full puzzle-and-R Gram for each selected batch")
    batch = max(batch_checks, key=lambda b: batch_checks[b]["max_scaled_error"])
    worst = batch_checks[batch]
    a, b = worst["worst_entry"]
    return {"tolerance": RMS_SCALED_TOL, "max_scaled_error": worst["max_scaled_error"],
            "batches_checked": list(batch_checks), "pairs_checked": len(BATCHES) * size * (size + 1) // 2,
            "worst_pair": {"batch": batch, "a": vector_ids[a], "b": vector_ids[b],
                           "saved_dot": worst["worst_saved_dot"], "replay_dot": worst["worst_replay_dot"],
                           "saved_norm_a": worst["worst_saved_norm_a"], "saved_norm_b": worst["worst_saved_norm_b"],
                           "absolute_error": worst["worst_absolute_error"]}}


def pilot(pack, scratch):
    """Only prescribed batch 0 (candidate and matching reference); retain its work for continuation."""
    start = time.perf_counter()
    meta, groups, rms = _read_pack(pack)
    model, layout = _model_and_layout(meta)
    n = len(meta["puzzle_ids"])
    scratch.mkdir(parents=True, exist_ok=True)
    phases = {"setup": time.perf_counter() - start}
    now = time.perf_counter()
    paths = _write_candidates(model, groups, BATCHES[0], n, scratch)
    phases["candidate"] = time.perf_counter() - now
    now = time.perf_counter()
    reference = scratch / "pilot-reference.f32"
    write_reference_vector(model, _reference_groups(groups, [BATCHES[0]], n), reference)
    phases["reference"] = time.perf_counter() - now
    now = time.perf_counter()
    weights = {m: np.array(w) for m, w in meta["weights"].items()}
    grams = _expanded_grams(paths, reference, layout, n)
    saved = _saved_gram(rms["candidate"][0], rms["reference"][0])
    checks, temporary_reference = _pilot_rms_checks(grams, saved, weights, puzzle_ids=meta["puzzle_ids"])
    phases["gram"] = time.perf_counter() - now
    now = time.perf_counter()
    _update_running_sums(paths, scratch)
    phases["accumulate"] = time.perf_counter() - now
    receipt = {"panel": meta["panel"], "batch": BATCHES[0], "pack_sha256": digest(pack / "pack.json"),
               "layout": layout, "rms_checks": checks, "temporary_reference_dots": temporary_reference,
               "phase_seconds": phases, "n_successes": meta["n_successes"],
               "n_nonempty": meta["n_nonempty"], "elapsed_seconds": time.perf_counter() - start,
               "gradient_bytes": 4 * layout[-1][2]}
    _write_json(scratch / "pilot.json", receipt)
    return receipt


def finish(pack, scratch, out):
    """Finish the other seven batches on the pilot's SSD after the budget gate."""
    start = time.perf_counter()
    receipt = json.loads((scratch / "pilot.json").read_text())
    if digest(pack / "pack.json") != receipt["pack_sha256"]:
        raise ValueError("pilot was executed with different packed inputs")
    meta, groups, rms = _read_pack(pack)
    model, layout = _model_and_layout(meta)
    if receipt["layout"] != [list(row) for row in layout]:
        raise ValueError("pilot parameter layout mismatches current untrained checkpoint")
    n = len(meta["puzzle_ids"])
    weights = {m: np.array(w) for m, w in meta["weights"].items()}
    scales = meta["scalars"]
    split_a, split_b = scratch / "half-a.f32", scratch / "half-b.f32"
    three = scratch / "other-three.f32"
    first_ref = scratch / "pilot-reference.f32"
    write_reference_vector(model, _reference_groups(groups, BATCHES[2::2], n), three)
    _linear_combination([first_ref, three], [0.25, 0.75], split_a)
    first_ref.unlink()
    three.unlink()
    write_reference_vector(model, _reference_groups(groups, BATCHES[1::2], n), split_b)
    split_gram = subset_grams([split_a, split_b], layout)
    split_saved = np.stack([rms["reference"][::2].mean(0), rms["reference"][1::2].mean(0)])
    checks = list(receipt["rms_checks"])
    checks.append(check_rms(split_gram["final_rmsnorm"], split_saved @ split_saved.T,
                            "reference halves", enforce=False))
    reference = scratch / "reference.f32"
    _linear_combination([split_a, split_b], [0.5, 0.5], reference)
    split_a.unlink()
    split_b.unlink()
    saved_ref = rms["reference"].mean(0)
    batch_grams = {key: [] for key in SETS}
    batch_checks = {}
    vector_ids = [*meta["puzzle_ids"], "R"]
    for i, b in enumerate(BATCHES):
        if i == 0:
            paths = {x: scratch / "candidate-0" / f"puzzle-{x}.f32" for x in range(n)
                     if groups["candidate", b, x]}
        else:
            paths = _write_candidates(model, groups, b, n, scratch)
        grams = _expanded_grams(paths, reference, layout, n)
        batch_validation = _validate_basis_and_updates(grams, _saved_gram(rms["candidate"][i], saved_ref),
                                                      weights, f"batch {b}", vector_ids=vector_ids)
        checks.extend(batch_validation)
        batch_checks[b] = batch_validation[0]
        for key, gram in grams.items():
            batch_grams[key].append(gram)
        if i:
            _update_running_sums(paths, scratch)
        for path in paths.values():
            path.unlink()
        (scratch / f"candidate-{b}").rmdir()
        print(f"Verified and released batch {b} puzzle gradients", flush=True)
    sums = {x: scratch / "sums" / f"puzzle-{x}.f32" for x in range(n)
            if (scratch / "sums" / f"puzzle-{x}.f32").exists()}
    mean_grams = _expanded_grams(sums, reference, layout, n, divisor=len(BATCHES))
    checks.extend(_validate_basis_and_updates(mean_grams, _saved_gram(rms["candidate"].mean(0), saved_ref),
                                              weights, "mean of selected batches", enforce=False))
    sets = {k: summarize_set(batch_grams[k], mean_grams[k], split_gram[k], weights, scales, BATCHES)
            for k in SETS}
    result = {k: meta[k] for k in ("panel", "batches", "puzzle_ids", "model", "revision", "manifest_sha256",
                                     "frozen_sha256", "assignment_sha256", "r", "scalars", "n_successes",
                                     "n_nonempty", "source_shards")}
    result.update(sets=sets, rms_checks=checks, rms_validation=_batch_rms_validation(batch_checks, vector_ids),
                  parameter_counts={s: sum(hi-lo for name, lo, hi in layout if s in parameter_sets(name)) for s in SETS},
                  reference_halves=[list(BATCHES[::2]), list(BATCHES[1::2])], pack_sha256=receipt["pack_sha256"],
                  pilot_elapsed_seconds=receipt["elapsed_seconds"], finish_elapsed_seconds=time.perf_counter()-start)
    with staged_directory(out) as dest:
        _write_json(dest / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    packing = sub.add_parser("pack")
    packing.add_argument("--root", type=Path, required=True)
    packing.add_argument("--raw-root", type=Path)
    packing.add_argument("--panel", choices=mech.PANELS, required=True)
    packing.add_argument("--manifest", type=Path, required=True)
    packing.add_argument("--frozen", type=Path, required=True)
    packing.add_argument("--out", type=Path, required=True)
    for stage in ("pilot", "finish"):
        worker = sub.add_parser(stage)
        worker.add_argument("--pack", type=Path, required=True)
        worker.add_argument("--scratch", type=Path, required=True)
        if stage == "finish":
            worker.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "pack":
        pack_panel(args.root, args.raw_root or args.root, args.panel, args.manifest, args.frozen, args.out)
    elif args.stage == "pilot":
        pilot(args.pack, args.scratch)
    else:
        finish(args.pack, args.scratch, args.out)


if __name__ == "__main__":
    main()
