"""Full-gradient column-2 extension over all 64 fixed eight-draw groups."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from . import full_model_panel as registered
from . import mechanism as mech
from .data import digest, load_panel
from .diagnostics import staged_directory
from .full_model_vectors import parameter_sets, write_reference_vector
from .schema import Response, read_responses

PROTOCOL = "all 64 batches, extension of the registered check"
BATCHES = tuple(range(64))


def registered_publications(repo, ref="origin/main"):
    """Require the two published registered summaries before opening either extension panel."""
    hashes = {}
    parameters = {}
    for panel in mech.PANELS:
        path = f"results/mechanism/full-model/{panel}/summary.json"
        result = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{path}"], capture_output=True)
        if result.returncode:
            raise ValueError(f"registered {panel} report is missing from {ref}")
        summary = json.loads(result.stdout)
        validation = summary["rms_validation"]
        if (summary["panel"] != panel or summary["batches"] != list(registered.BATCHES)
                or validation["batches_checked"] != list(registered.BATCHES)
                or validation["tolerance"] != registered.RMS_SCALED_TOL
                or not 0 <= validation["max_scaled_error"] <= registered.RMS_SCALED_TOL):
            raise ValueError(f"invalid registered {panel} summary on {ref}")
        hashes[panel] = hashlib.sha256(result.stdout).hexdigest()
        parameters[panel] = summary["parameter_counts"]["all"]
    if len(set(parameters.values())) != 1 or min(parameters.values()) < 1:
        raise ValueError("registered panels have incompatible full-model parameter counts")
    required = [f"results/mechanism/full-model/{panel}/README.md" for panel in mech.PANELS]
    required += [f"results/poster/full-model-check.{suffix}" for suffix in ("png", "pdf")]
    for path in required:
        if subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{ref}:{path}"],
                          capture_output=True).returncode:
            raise ValueError(f"registered report artifact {path} is missing from {ref}")
    return hashes, parameters


def _write_pool(stream, raw_root, root, panel, pool, ids, rewards, keep, source, checkpoint, manifest_hash):
    counts = np.zeros((len(BATCHES), len(ids)), dtype=int)
    for chunk in range(len(ids) // mech.PUZZLES_PER_SHARD):
        shard = f"{panel}-{pool}-{chunk}"
        meta = json.loads((root / "shards" / shard / "shard.json").read_text())
        path = raw_root / "shards" / shard / "responses.jsonl"
        if (meta["checkpoint_id"] != checkpoint or meta["manifest_sha256"] != manifest_hash
                or (meta["panel"], meta["pool"], meta["chunk"]) != (panel, pool, chunk)
                or meta["sample_seed"] != mech.SAMPLE_SEED or meta["dtype"] != "float32"
                or digest(path) != source["shards"][shard]["responses.jsonl"]):
            raise ValueError(f"incorrect response shard identity or digest for {shard}")
        pool_id = f"{checkpoint}/mechanism/{panel}/{pool}"
        total = 0
        for index, row in enumerate(read_responses(path)):
            local, draw = divmod(index, mech.POOLS[pool])
            x = chunk * mech.PUZZLES_PER_SHARD + local
            pid = ids[x]
            seed = mech.derived_seed(mech.SAMPLE_SEED, "mechanism", panel, pool, pid)
            if (row.sample_id != f"{pool_id}/{pid}/{seed}/{draw}" or row.checkpoint_id != checkpoint
                    or row.pool != pool_id or row.puzzle_id != pid or row.reward != rewards[x, draw]):
                raise ValueError(f"invalid draw {index} in {shard}")
            total += 1
            if row.reward and keep[x, draw]:
                b = draw // mech.GROUP
                counts[b, x] += 1
                stream.write(json.dumps({"pool": pool, "batch": b, "puzzle": x, "row": vars(row)},
                                        separators=(",", ":")) + "\n")
        if total != mech.PUZZLES_PER_SHARD * mech.POOLS[pool]:
            raise ValueError(f"incomplete response shard {shard}")
    expected = (rewards & keep).reshape(len(ids), len(BATCHES), mech.GROUP).sum(2).T
    if not np.array_equal(counts, expected):
        raise ValueError(f"packed {pool} groups differ from the original rewards and masks")
    return counts


def pack_panel(root, raw_root, panel, manifest, frozen_path, out):
    publications, parameters = registered_publications(registered.REPO)
    source = json.loads((registered.REPO / "results/mechanism" / panel / "summary.json").read_text())
    frozen = json.loads(frozen_path.read_text())["column2"]
    original = source["columns"]["column2"]
    if (frozen["r"] != original["r"] or frozen["scalars"] != original["scalars"]
            or (panel == "confirmation" and digest(frozen_path) != source["frozen_sha256"])):
        raise ValueError("extension inputs differ from the published discovery freeze")
    cfg = json.loads((registered.REPO / "configs/main.json").read_text())
    checkpoint = f"{cfg['model']}@{cfg['revision']}"
    data = mech.load_panel_data(root, panel)
    ids = [p.puzzle_id for p in load_panel(manifest, panel)]
    assignment = root / "assignment.json"
    if (data.puzzle_ids != ids or data.retention != source["retention"] or data.meta["shards"] != source["shards"]
            or data.retention != json.loads(assignment.read_text())[panel]):
        raise ValueError("extension puzzle, assignment or shard identities differ from the published column")
    prep = mech.prepare(data, "column2")
    multipliers, _, _ = mech.rate_weights(prep.old_success, prep.target_success,
                                          prep.unmasked_old_success, prep.t, frozen["r"], "column2")
    weights = registered.method_weights(prep.t, multipliers)
    candidate = prep.contributions["uncorrected"].transpose(1, 0, 2)
    reference = prep.reference.mean(0)
    direct = mech.batch_updates(prep, multipliers, mech.permutations(len(ids)))
    for name, w in weights.items():
        if not np.allclose(np.einsum("vp,bpd->vbd", w, candidate), direct[name], rtol=5e-13, atol=1e-14):
            raise ArithmeticError(f"{name} extension weights differ from mechanism.batch_updates")
    manifest_hash = digest(manifest)
    counts = {}
    with staged_directory(out) as dest:
        with (dest / "successes.jsonl").open("w") as stream:
            for pool in ("candidate", "reference"):
                rewards = data.pools[pool].rewards.astype(bool)
                keep = np.ones_like(rewards)
                if pool == "candidate":
                    keep = np.stack([mech.retention_mask(panel, pool, pid, t, mech.POOLS[pool])
                                     for pid, t in zip(ids, prep.t, strict=True)])
                counts[pool] = _write_pool(stream, raw_root, root, panel, pool, ids, rewards, keep,
                                           source, checkpoint, manifest_hash)
        np.savez(dest / "rms.npz", candidate=candidate, reference=reference)
        meta = {"panel": panel, "protocol": PROTOCOL, "batches": list(BATCHES), "puzzle_ids": ids,
                "registered_publications": publications, "parameter_count": parameters[panel],
                "model": cfg["model"], "revision": cfg["revision"],
                "manifest_sha256": manifest_hash, "frozen_sha256": digest(frozen_path),
                "assignment_sha256": digest(assignment), "source_shards": source["shards"],
                "scalars": frozen["scalars"], "r": frozen["r"], "weights": {k: w.tolist() for k, w in weights.items()},
                "group_successes": {k: c.tolist() for k, c in counts.items()},
                "n_nonempty": {k: (c > 0).sum(1).tolist() for k, c in counts.items()},
                "n_successes": {k: c.sum(1).tolist() for k, c in counts.items()},
                "files": {f: digest(dest / f) for f in ("successes.jsonl", "rms.npz")}}
        registered._write_json(dest / "pack.json", meta)


def _read_pack(path):
    meta = json.loads((path / "pack.json").read_text())
    if (meta["protocol"] != PROTOCOL or meta["batches"] != list(BATCHES)
            or set(meta["registered_publications"]) != set(mech.PANELS)
            or set(meta["files"]) != {"rms.npz", "successes.jsonl"}
            or any(digest(path / k) != h for k, h in meta["files"].items())):
        raise ValueError("invalid extension pack")
    groups = defaultdict(list)
    ids = meta["puzzle_ids"]
    with (path / "successes.jsonl").open() as f:
        for line in f:
            item = json.loads(line)
            pool, b, x = item["pool"], item["batch"], item["puzzle"]
            row = Response(**item["row"])
            if (pool not in ("candidate", "reference") or b not in BATCHES or not 0 <= x < len(ids)
                    or row.puzzle_id != ids[x] or row.reward != 1
                    or int(row.sample_id.rsplit("/", 1)[1]) // mech.GROUP != b):
                raise ValueError("invalid packed extension group")
            groups[pool, b, x].append(row)
    for pool in ("candidate", "reference"):
        counts = np.array([[len(groups[pool, b, x]) for x in range(len(ids))] for b in BATCHES])
        if (not np.array_equal(counts, meta["group_successes"][pool])
                or not np.array_equal((counts > 0).sum(1), meta["n_nonempty"][pool])
                or not np.array_equal(counts.sum(1), meta["n_successes"][pool])):
            raise ValueError(f"extension {pool} counts differ from the packing record")
    with np.load(path / "rms.npz") as z:
        rms = {k: z[k] for k in ("candidate", "reference")}
    if (rms["candidate"].ndim != 3 or rms["candidate"].shape[:2] != (len(BATCHES), len(ids))
            or rms["reference"].shape != (len(BATCHES), rms["candidate"].shape[2])):
        raise ValueError("extension saved RMSNorm bases have incompatible shapes")
    return meta, groups, rms


def storage_slabs(parameters, active_groups, free_bytes, *, safety_bytes=8 * 1024**3):
    """Reserve the incoming batch plus reference gradients, and tile the remainder."""
    active = np.asarray(active_groups)
    if parameters < 1 or active.shape != (len(BATCHES),) or np.any(active < 0):
        raise ValueError("invalid dimensions for extension storage")
    vector_bytes = 4 * parameters
    reserve = (int(active.max()) + 3) * vector_bytes + safety_bytes
    if free_bytes <= reserve:
        raise ValueError("insufficient scratch for a single candidate batch and reference vectors")
    cells = int(active.sum())
    width = parameters if not cells else min(parameters, (free_bytes - reserve) // (4 * cells))
    if width < 1:
        raise ValueError("insufficient scratch for a parameter tile from each nonempty group")
    return [(lo, min(lo + width, parameters)) for lo in range(0, parameters, width)]


def _references(model, groups, n, layout, scratch, *, write=None):
    write = write_reference_vector if write is None else write
    even, odd, reference = (scratch / name for name in ("even.f32", "odd.f32", "reference.f32"))
    write(model, registered._reference_groups(groups, BATCHES[::2], n), even)
    write(model, registered._reference_groups(groups, BATCHES[1::2], n), odd)
    split_grams = registered.subset_grams([even, odd], layout)
    registered._linear_combination([even, odd], [.5, .5], reference)
    even.unlink()
    odd.unlink()
    return reference, split_grams


def _spool_and_grams(spool, batch, paths, reference, layout, n, slab, *, tile_width=None):
    """Derive the batch Gram and the first spool slab from the same reads of the raw files."""
    from .full_model_bootstrap import TILE_WIDTH, _signature

    tile_width = TILE_WIDTH if tile_width is None else tile_width
    config = _signature(layout, tile_width, slab)
    positions = sorted(paths)
    arrays = [np.memmap(paths[x], mode="r", dtype=np.float32) for x in positions]
    ref = np.memmap(reference, mode="r", dtype=np.float32)
    if any(a.size != layout[-1][2] for a in [*arrays, ref]):
        raise ValueError("extension gradient files have incompatible parameter counts")
    active = len(positions)
    grams = {s: np.zeros((active + 1, active + 1), dtype=np.float64) for s in registered.SETS}
    block_width = max(1, registered.BLOCK // tile_width) * tile_width
    path = spool / f"batch-{batch}"
    with staged_directory(path) as dest:
        with (dest / "tiles.f32").open("wb") as stream:
            for name, lo, hi in layout:
                # Align the spool region's first tile to its own left boundary.
                # Prefix/suffix coordinates contribute only to the full-parameter Gram.
                first, end = np.clip(slab, lo, hi)
                for start, stop, write in ((lo, first, False), (first, end, True), (end, hi, False)):
                    for i in range(start, stop, block_width):
                        j = min(i + block_width, stop)
                        block = np.empty((active + 1, j - i), dtype=np.float32)
                        for a, source in enumerate(arrays):
                            block[a] = source[i:j]
                        block[-1] = ref[i:j]
                        fp64 = block.astype(np.float64)
                        product = fp64 @ fp64.T
                        for s in parameter_sets(name):
                            grams[s] += product
                        if write and active:
                            # File order is tile, active puzzle, coordinate.
                            full_tiles, remainder = divmod(j - i, tile_width)
                            last = full_tiles * tile_width
                            if full_tiles:
                                tiles = block[:-1, :last].reshape(active, full_tiles, tile_width)
                                np.ascontiguousarray(tiles.transpose(1, 0, 2)).tofile(stream)
                            if remainder:
                                np.ascontiguousarray(block[:-1, last:]).tofile(stream)
        registered._write_json(dest / "batch.json", {**config, "batch": batch, "puzzles": positions})
    keys = [*positions, n]
    expanded = {}
    for s, g in grams.items():
        if not np.isfinite(g).all():
            raise FloatingPointError("nonfinite extension gradient inner product")
        expanded[s] = np.zeros((n + 1, n + 1), dtype=np.float64)
        expanded[s][np.ix_(keys, keys)] = g
    return expanded


def _rms_validation(checks, ids):
    size = len(ids)
    if list(checks) != list(BATCHES) or any(
            not c["passed"] or not c["enforced"] or c["inner_products"] != size**2 for c in checks.values()):
        raise ValueError("extension requires the full puzzle-and-R validation at every batch")
    b = max(checks, key=lambda batch: checks[batch]["max_scaled_error"])
    c = checks[b]
    i, j = c["worst_entry"]
    return {"tolerance": registered.RMS_SCALED_TOL, "max_scaled_error": c["max_scaled_error"],
            "batches_checked": list(checks), "pairs_checked": len(BATCHES) * size * (size + 1) // 2,
            "worst_pair": {"batch": b, "a": ids[i], "b": ids[j], "saved_dot": c["worst_saved_dot"],
                           "replay_dot": c["worst_replay_dot"], "saved_norm_a": c["worst_saved_norm_a"],
                           "saved_norm_b": c["worst_saved_norm_b"], "absolute_error": c["worst_absolute_error"]}}


def _set_results(grams, splits, weights, scales, bootstrap):
    sets = {}
    for name, batch_grams in grams.items():
        by_batch = [registered.moments(g, weights, scales) for g in batch_grams]
        methods = {}
        for method in weights:
            per_batch = []
            for b, moments in enumerate(by_batch):
                v = moments[method]
                per_batch.append({"batch": b, "gradient_norm2": float(v["norm2"].mean()),
                                  "gradient_norm": float(np.sqrt(v["norm2"]).mean()),
                                  "gradient_dot_reference": float(v["dot"].mean()),
                                  "raw_error": float(v["raw"].mean()), "scaled_error": float(v["scaled"].mean())})
            methods[method] = {**bootstrap["point_estimates"][name][method], "per_batch": per_batch,
                               "ci95": bootstrap["parameter_sets"][name][method]}
        halves = splits[name]
        sets[name] = {"reference_norm2": float(batch_grams[0][-1, -1]),
                      "reference_split_half_cosine": registered._cosines(halves[0, 1], halves[0, 0] * halves[1, 1]),
                      "methods": methods}
    return sets


def _disk_available(scratch, disk_limit_mib):
    if not 0 < disk_limit_mib <= 3 * 1024**2:
        raise ValueError("invalid Modal ephemeral disk quota in MiB")
    scratch.mkdir(parents=True, exist_ok=True)
    return min(shutil.disk_usage(scratch).free, disk_limit_mib * 1024**2)


def _parameter_counts(layout):
    return {s: sum(hi - lo for name, lo, hi in layout if s in parameter_sets(name)) for s in registered.SETS}


def run(pack, scratch, out, *, device="cuda", max_candidate_passes=1, disk_limit_mib=512 * 1024):
    from .full_model_bootstrap import cross_batch_grams, spool_batch

    if out.exists():
        raise FileExistsError(out)
    start = time.perf_counter()
    meta, groups, rms = _read_pack(pack)
    p = len(meta["puzzle_ids"])
    ids = [*meta["puzzle_ids"], "R"]
    weights = {k: np.asarray(v) for k, v in meta["weights"].items()}
    available = _disk_available(scratch, disk_limit_mib)
    slabs = storage_slabs(meta["parameter_count"], meta["n_nonempty"]["candidate"], available)
    if len(slabs) > max_candidate_passes:
        raise RuntimeError(f"extension needs {len(slabs)} candidate passes, costed for {max_candidate_passes}")
    model, layout = registered._model_and_layout(meta)
    if layout[-1][2] != meta["parameter_count"]:
        raise ValueError("extension model size differs from the published registered check")
    grams = {s: [] for s in registered.SETS}
    validation = {}
    cross = None
    with tempfile.TemporaryDirectory(dir=scratch, prefix="extension-") as tmp:
        work = Path(tmp)
        ref, split = _references(model, groups, p, layout, work)
        direct_reference = rms["reference"].mean(0)
        for ix, slab in enumerate(slabs):
            with tempfile.TemporaryDirectory(dir=work, prefix="tiles-") as spill:
                spool = Path(spill)
                for b in BATCHES:
                    paths = registered._write_candidates(model, groups, b, p, work)
                    if ix == 0:
                        g = _spool_and_grams(spool, b, paths, ref, layout, p, slab)
                        saved = registered._saved_gram(rms["candidate"][b], direct_reference)
                        validation[b] = registered.check_rms(g["final_rmsnorm"], saved, f"batch {b}", vector_ids=ids)
                        for s in registered.SETS:
                            grams[s].append(g[s])
                    else:
                        spool_batch(spool, b, paths, layout, slab=slab)
                    for path in paths.values():
                        path.unlink()
                    (work / f"candidate-{b}").rmdir()
                    print(f"Extension slab {ix + 1}/{len(slabs)}: released candidate batch {b}", flush=True)
                part = cross_batch_grams(spool, layout, weights, device=device, slab=slab)
                if cross is None:
                    cross = part
                else:
                    for s in registered.SETS:
                        for name in weights:
                            cross[s][name] += part[s][name]
    return _publish(pack, out, meta, weights, grams, split, cross, validation, _parameter_counts(layout),
                    execution={"candidate_passes": len(slabs)}, start=start)


def _publish(pack, out, meta, weights, grams, split, cross, validation, parameter_counts, *, execution, start):
    from .full_model_bootstrap import bootstrap_intervals

    rms_validation = _rms_validation(validation, [*meta["puzzle_ids"], "R"])
    bootstrap = bootstrap_intervals(None, None, weights, meta["scalars"], grams, meta["panel"], cross_grams=cross)
    result = {k: meta[k] for k in ("panel", "protocol", "batches", "puzzle_ids", "model", "revision",
                                   "registered_publications", "manifest_sha256", "frozen_sha256",
                                   "assignment_sha256", "scalars", "r", "n_successes", "n_nonempty", "source_shards")}
    result.update(sets=_set_results(grams, split, weights, meta["scalars"], bootstrap),
                  rms_validation=rms_validation, rms_checks=[validation[b] for b in BATCHES],
                  reference_halves=[list(BATCHES[::2]), list(BATCHES[1::2])], pack_sha256=digest(pack / "pack.json"),
                  parameter_counts=parameter_counts,
                  bootstrap={k: bootstrap[k] for k in ("seed", "replicates", "confidence", "defined_replicates")},
                  **execution, elapsed_seconds=time.perf_counter() - start)
    with staged_directory(out) as dest:
        registered._write_json(dest / "summary.json", result)
    return result


def map_batches(pack, scratch, out, batches, *, disk_limit_mib=512 * 1024):
    """Differentiate only this worker's batch assignments and release their local vectors in order."""
    from .full_model_extension_tiles import write_batch_gradients, write_reference_gradients

    start = time.perf_counter()
    batches = list(batches)
    if not batches or batches != sorted(set(batches)) or not set(batches).issubset(BATCHES):
        raise ValueError("each map needs unique ordered batch numbers in 0..63")
    if out.exists():
        raise FileExistsError(out)
    meta, groups, _ = _read_pack(pack)
    n = len(meta["puzzle_ids"])
    vector_bytes = 4 * meta["parameter_count"]
    available = _disk_available(scratch, disk_limit_mib)
    # The launcher separately budgets shared capacity across all sibling mappers.
    active = sum(meta["n_nonempty"]["candidate"][b] for b in batches)
    if available < (active + len({b % 2 for b in batches})) * vector_bytes:
        raise ValueError("insufficient local disk for this mapper's candidate and reference blocks")
    model, layout = registered._model_and_layout(meta)
    if layout[-1][2] != meta["parameter_count"]:
        raise ValueError("extension map has an incompatible parameter layout")
    with staged_directory(out) as dest:
        for parity, name in enumerate(("even", "odd")):
            owned = [b for b in batches if b % 2 == parity]
            if owned:
                write_reference_gradients(dest, name, model, registered._reference_groups(groups, owned, n), layout)
        for b in batches:
            write_batch_gradients(dest, b, model, {x: groups["candidate", b, x] for x in range(n)}, layout, n)
            print(f"Mapped and released candidate batch {b}", flush=True)
        record = {"protocol": PROTOCOL, "panel": meta["panel"], "pack_sha256": digest(pack / "pack.json"),
                  "batches": batches, "layout": layout, "n_puzzles": n,
                  "elapsed_seconds": time.perf_counter() - start}
        registered._write_json(dest / "map.json", record)
    return record


def _map_records(maps, pack_hash, meta):
    records = []
    for directory in maps:
        path = directory / "map.json"
        record = json.loads(path.read_text())
        if (record["protocol"] != PROTOCOL or record["pack_sha256"] != pack_hash
                or record["panel"] != meta["panel"] or record["n_puzzles"] != len(meta["puzzle_ids"])
                or record["layout"][-1][2] != meta["parameter_count"] or not record["batches"]):
            raise ValueError("map identity differs from the panel pack")
        records.append((directory, record, digest(path)))
    records.sort(key=lambda item: item[1]["batches"][0])
    if (sorted(b for _, m, _ in records for b in m["batches"]) != list(BATCHES)
            or any(m["layout"] != records[0][1]["layout"] for _, m, _ in records)):
        raise ValueError("batch maps must form a disjoint and complete 64-batch partition with one layout")
    return records


def partial(pack, maps, out, lo, hi, *, device="cuda"):
    """Read one coordinate range across all batch maps. This stage never differentiates responses."""
    from .full_model_extension_tiles import reduce_tiles

    start = time.perf_counter()
    if out.exists():
        raise FileExistsError(out)
    meta = json.loads((pack / "pack.json").read_text())
    pack_hash = digest(pack / "pack.json")
    records = _map_records(maps, pack_hash, meta)
    if not 0 <= lo < hi <= meta["parameter_count"]:
        raise ValueError("invalid extension reduction stripe")
    layout = records[0][1]["layout"]
    n = len(meta["puzzle_ids"])
    weights = {k: np.asarray(v) for k, v in meta["weights"].items()}
    basis, dots, splits, refs, cross = reduce_tiles([d for d, _, _ in records], layout, weights, n,
                                                   (lo, hi), device=device)
    tensors = {}
    for s in registered.SETS:
        tensors[f"dot_{s}"] = dots[s]
        tensors[f"basis_{s}"] = basis[s]
        tensors[f"split_{s}"] = splits[s]
        tensors[f"ref_{s}"] = np.asarray(refs[s], dtype=np.float64)
        for name in weights:
            tensors[f"cross_{s}_{name}"] = cross[s][name]
    with staged_directory(out) as dest:
        path = dest / "grams.npz"
        np.savez(path, **tensors)
        record = {"protocol": PROTOCOL, "panel": meta["panel"], "pack_sha256": pack_hash, "slab": [lo, hi],
                  "map_sha256": [h for _, _, h in records], "parameter_counts": _parameter_counts(layout),
                  "map_batches": [m["batches"] for _, m, _ in records], "grams_sha256": digest(path),
                  "elapsed_seconds": time.perf_counter() - start}
        registered._write_json(dest / "partial.json", record)
    return record


def reduce_partials(pack, partials, out):
    """Assemble complete Gram matrices before checking RMSNorm or computing bootstrap intervals."""
    start = time.perf_counter()
    if out.exists():
        raise FileExistsError(out)
    meta, _, rms = _read_pack(pack)
    pack_hash = digest(pack / "pack.json")
    ids = [*meta["puzzle_ids"], "R"]
    n = len(ids) - 1
    weights = {k: np.asarray(v) for k, v in meta["weights"].items()}
    records = [(directory, json.loads((directory / "partial.json").read_text())) for directory in partials]
    records.sort(key=lambda pair: pair[1]["slab"][0])
    bound = 0
    for _, m in records:
        lo, hi = m["slab"]
        if (lo != bound or hi <= lo or m["pack_sha256"] != pack_hash or m["protocol"] != PROTOCOL
                or m["panel"] != meta["panel"] or m["map_sha256"] != records[0][1]["map_sha256"]
                or m["map_batches"] != records[0][1]["map_batches"]
                or m["parameter_counts"] != records[0][1]["parameter_counts"]):
            raise ValueError("reduction stripes overlap, leave a gap, or refer to different batch maps")
        bound = hi
    if bound != meta["parameter_count"]:
        raise ValueError("incomplete full-model coordinate coverage")
    first = records[0][1]
    if (first["parameter_counts"]["all"] != bound
            or sorted(b for part in first["map_batches"] for b in part) != list(BATCHES)):
        raise ValueError("invalid 64-batch map coverage or parameter counts")
    tensors = {}
    expected = {}
    for s in registered.SETS:
        expected.update({f"basis_{s}": (len(BATCHES), n, n), f"dot_{s}": (len(BATCHES), n),
                         f"split_{s}": (2, 2), f"ref_{s}": ()})
        for name, w in weights.items():
            expected[f"cross_{s}_{name}"] = (len(w), len(BATCHES), len(BATCHES))
    for directory, record in records:
        path = directory / "grams.npz"
        if digest(path) != record["grams_sha256"]:
            raise ValueError("stripe result digest mismatch")
        with np.load(path) as z:
            if set(z.files) != set(expected):
                raise ValueError("unexpected or missing stripe arrays")
            for key, shape in expected.items():
                a = z[key]
                if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
                    raise ValueError(f"invalid FP64 stripe array {key}")
                if key in tensors:
                    tensors[key] += a
                else:
                    tensors[key] = a
    grams, split, cross = {}, {}, {}
    for s in registered.SETS:
        g = np.empty((len(BATCHES), n + 1, n + 1), dtype=np.float64)
        g[:, :-1, :-1] = tensors[f"basis_{s}"]
        g[:, :-1, -1] = g[:, -1, :-1] = tensors[f"dot_{s}"]
        g[:, -1, -1] = tensors[f"ref_{s}"]
        grams[s] = g
        split[s] = tensors[f"split_{s}"]
        cross[s] = {name: tensors[f"cross_{s}_{name}"] for name in weights}
    saved_ref = rms["reference"].mean(0)
    checks = {b: registered.check_rms(grams["final_rmsnorm"][b], registered._saved_gram(rms["candidate"][b], saved_ref),
                                      f"batch {b}", vector_ids=ids) for b in BATCHES}
    execution = {"candidate_passes": 1, "map_batches": first["map_batches"],
                 "map_sha256": first["map_sha256"], "reduction_stripes": [m["slab"] for _, m in records]}
    return _publish(pack, out, meta, weights, grams, split, cross, checks, first["parameter_counts"],
                    execution=execution, start=start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    packing = commands.add_parser("pack")
    packing.add_argument("--root", type=Path, required=True)
    packing.add_argument("--raw-root", type=Path)
    packing.add_argument("--panel", choices=mech.PANELS, required=True)
    packing.add_argument("--manifest", type=Path, required=True)
    packing.add_argument("--frozen", type=Path, required=True)
    packing.add_argument("--out", type=Path, required=True)
    worker = commands.add_parser("run")
    for name in ("pack", "scratch", "out"):
        worker.add_argument(f"--{name}", type=Path, required=True)
    worker.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="cross-batch Gram backend")
    worker.add_argument("--max-candidate-passes", type=int, default=1)
    worker.add_argument("--disk-limit-mib", type=int, default=512 * 1024,
                        help="actual quota requested from Modal, in MiB")
    mapper = commands.add_parser("map")
    for name in ("pack", "scratch", "out"):
        mapper.add_argument(f"--{name}", type=Path, required=True)
    mapper.add_argument("--batches", required=True, help="ordered batch IDs separated by commas")
    mapper.add_argument("--disk-limit-mib", type=int, default=512 * 1024)
    stripe = commands.add_parser("partial")
    stripe.add_argument("--maps", type=Path, action="append", required=True, help="repeat for each map directory")
    stripe.add_argument("--lo", type=int, required=True)
    stripe.add_argument("--hi", type=int, required=True)
    stripe.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    reducer = commands.add_parser("reduce")
    reducer.add_argument("--partial", type=Path, action="append", required=True, help="repeat for each stripe")
    for command in (stripe, reducer):
        command.add_argument("--pack", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pack":
        pack_panel(args.root, args.raw_root or args.root, args.panel, args.manifest, args.frozen, args.out)
    elif args.command == "run":
        run(args.pack, args.scratch, args.out, device=args.device, max_candidate_passes=args.max_candidate_passes,
            disk_limit_mib=args.disk_limit_mib)
    elif args.command == "map":
        map_batches(args.pack, args.scratch, args.out, [int(b) for b in args.batches.split(",")],
                    disk_limit_mib=args.disk_limit_mib)
    elif args.command == "partial":
        partial(args.pack, args.maps, args.out, args.lo, args.hi, device=args.device)
    else:
        reduce_partials(args.pack, args.partial, args.out)


if __name__ == "__main__":
    main()
