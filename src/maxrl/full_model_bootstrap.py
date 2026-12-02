"""Exact candidate-batch bootstrap for full-gradient geometry with a fixed reference."""

from contextlib import ExitStack
import hashlib
from itertools import islice
import json
from pathlib import Path

import numpy as np

from .diagnostics import staged_directory
from .full_model_panel import SETS, moments
from .full_model_vectors import parameter_sets
from .mechanism import derived_seed

N_BATCHES = 64
N_RESAMPLES = 1000
TILE_WIDTH = 8192
GATHER_BUFFER_BYTES = 1024**3
SPOOL_BUFFER_BYTES = 64 * 1024**2


def _signature(layout, tile_width, slab):
    if tile_width <= 0:
        raise ValueError("tile_width must be positive")
    lo, hi = (0, layout[-1][2]) if slab is None else slab
    if not 0 <= lo < hi <= layout[-1][2]:
        raise ValueError("invalid parameter slab")
    fingerprint = hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest()
    return {"layout_sha256": fingerprint, "tile_width": tile_width, "slab": [lo, hi]}


def _tiles(layout, tile_width, slab):
    lo, hi = slab
    for name, start, stop in layout:
        stop = min(stop, hi)
        for i in range(max(start, lo), stop, tile_width):
            yield name, i, min(i + tile_width, stop)


def _windows(tiles, tile_width, rows, byte_limit):
    n_tiles = max(1, min(128, byte_limit // (4 * rows * tile_width)))
    while window := tuple(islice(tiles, n_tiles)):
        yield window


def spool_batch(spool, batch, paths, layout, *, tile_width=TILE_WIDTH, slab=None):
    """Transpose one batch's active puzzle vectors into a sequential tile stream.

    Call before releasing this batch's vectors. Use a new spool directory per slab.
    Only one contiguous slice of each active vector is materialized at any time.
    """
    config = _signature(layout, tile_width, slab)
    positions = sorted(paths)
    arrays = [np.memmap(paths[x], mode="r", dtype=np.float32) for x in positions]
    if any(a.size != layout[-1][2] for a in arrays):
        raise ValueError("puzzle vector length differs from layout")
    dest = Path(spool) / f"batch-{batch}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with staged_directory(dest) as temp:
        with (temp / "tiles.f32").open("wb") as stream:
            if arrays:
                tiles = _tiles(layout, tile_width, config["slab"])
                for window in _windows(tiles, tile_width, len(arrays), SPOOL_BUFFER_BYTES):
                    # Read consecutive model coordinates from each file; emit exactly
                    # the same on-disk tile ordering in one larger sequential write.
                    first, last = window[0][1], window[-1][2]
                    source = np.stack([a[first:last] for a in arrays])
                    packed = np.empty(source.size, dtype=np.float32)
                    for _, lo, hi in window:
                        out = packed[(lo-first)*len(arrays):(hi-first)*len(arrays)]
                        out.reshape(len(arrays), hi-lo)[:] = source[:, lo-first:hi-first]
                    packed.tofile(stream)
        (temp / "batch.json").write_text(json.dumps({**config, "batch": batch, "puzzles": positions}))


def _unique_weights(weights):
    widths = {name: len(w) for name, w in weights.items()}
    unique, inverse = np.unique(np.vstack(list(weights.values())), axis=0, return_inverse=True)
    selectors = {}
    start = 0
    for name, size in widths.items():
        selectors[name] = inverse[start:start + size]
        start += size
    return unique.astype(np.float64), selectors


def _buffered_tiles(streams, positions, layout, tile_width, slab):
    """Read a multi-tile window per batch file, then yield one coordinate tile to BLAS."""
    counts = np.asarray([len(p) for p in positions])
    offsets = np.r_[0, counts.cumsum()]
    n_active = int(counts.max())
    host = np.zeros((len(counts), n_active * tile_width), dtype=np.float32)
    # A single scratch buffer holds at most 1 GiB across all batch files. GPU
    # transfers remain one original tile wide. Reuse the buffers across windows.
    packed = np.empty(0, dtype=np.float32)
    for window in _windows(_tiles(layout, tile_width, slab), tile_width, int(offsets[-1]), GATHER_BUFFER_BYTES):
        first, last = window[0][1], window[-1][2]
        width = last - first
        boundaries = width * offsets
        if packed.size < boundaries[-1]:
            packed = np.empty(boundaries[-1], dtype=np.float32)
        for b, n in enumerate(counts):
            if n:
                target = packed[boundaries[b]:boundaries[b + 1]]
                if streams[b].readinto(target) != target.nbytes:
                    raise ValueError(f"incomplete tile window in batch {b}")
        for name, lo, hi in window:
            t = hi-lo
            for b, n in enumerate(counts):
                if n:
                    start = boundaries[b] + (lo-first) * n
                    host[b, :n*t] = packed[start:start + n*t]
            yield name, host[:, :n_active*t].reshape(len(counts), n_active, t)


def cross_batch_grams(spool, layout, weights, *, device="cpu", tile_width=TILE_WIDTH, slab=None):
    """Exact cross-batch Grams per method/variant/set, optionally for one parameter slab."""
    config = _signature(layout, tile_width, slab)
    files, positions = [], []
    unique, selectors = _unique_weights(weights)
    for b in range(N_BATCHES):
        directory = Path(spool) / f"batch-{b}"
        meta = json.loads((directory / "batch.json").read_text())
        pos = meta["puzzles"]
        if (any(meta[key] != value for key, value in config.items()) or meta["batch"] != b
                or pos != sorted(set(pos)) or any(x < 0 or x >= unique.shape[1] for x in pos)):
            raise ValueError(f"incompatible tile stream for batch {b}")
        positions.append(pos)
        files.append(directory / "tiles.f32")
        if files[-1].stat().st_size != len(pos) * (config["slab"][1] - config["slab"][0]) * 4:
            raise ValueError(f"incomplete tile stream for batch {b}")
    n_active = max(map(len, positions))
    shape = (len(unique), N_BATCHES, N_BATCHES)
    cross = {kind: np.zeros(shape, dtype=np.float64) for kind in SETS}
    if n_active:
        # Batches need different sets of puzzles. Pad only to the maximum active
        # count, and gather the same frozen variant weights at those exact positions.
        mixed = np.zeros((N_BATCHES, len(unique), n_active), dtype=np.float64)
        for b, pos in enumerate(positions):
            mixed[b, :, :len(pos)] = unique[:, pos]
        if device != "cpu":
            import torch
            mixed = torch.as_tensor(mixed, device=device)
            cross = {k: torch.as_tensor(v, device=device) for k, v in cross.items()}
        with ExitStack() as stack:
            streams = [stack.enter_context(f.open("rb")) for f in files]
            for name, tile in _buffered_tiles(streams, positions, layout, tile_width, config["slab"]):
                if device == "cpu":
                    updates = (mixed @ tile.astype(np.float64)).transpose(1, 0, 2)
                    gram = updates @ updates.transpose(0, 2, 1)
                else:
                    inputs = torch.as_tensor(tile, device=device, dtype=torch.float64)
                    updates = torch.bmm(mixed, inputs).transpose(0, 1).contiguous()
                    gram = torch.bmm(updates, updates.transpose(1, 2))
                for kind in parameter_sets(name):
                    cross[kind] += gram
        if device != "cpu":
            cross = {k: v.cpu().numpy() for k, v in cross.items()}
    return {kind: {m: g[idx] for m, idx in selectors.items()} for kind, g in cross.items()}


def _summary(values):
    point = float(values[0]) if np.isfinite(values[0]) else None
    draws = values[1:]
    n_defined = int(np.isfinite(draws).sum())
    interval = np.quantile(draws, [.025, .975]).tolist() if n_defined == len(draws) else None
    return point, interval, n_defined


def bootstrap_intervals(spool, layout, weights, scales, batch_grams, panel, *, device="cpu",
                        tile_width=TILE_WIDTH, cross_grams=None):
    """Use identical resampled candidate indices in every method, variant and parameter set."""
    if panel not in ("discovery", "confirmation"):
        raise ValueError("unknown mechanism panel")
    if cross_grams is None:
        cross_grams = cross_batch_grams(spool, layout, weights, device=device, tile_width=tile_width)
    seed = derived_seed(62305, "full-model-extension", panel)
    draws = np.random.default_rng(seed).integers(N_BATCHES, size=(N_RESAMPLES, N_BATCHES))
    # The first row weights all batches equally and gives the full-panel point estimate.
    freq = np.zeros((N_RESAMPLES + 1, N_BATCHES), dtype=np.float64)
    freq[0] = 1
    np.add.at(freq[1:], (np.arange(N_RESAMPLES)[:, None], draws), 1)
    freq /= N_BATCHES
    points, intervals, n_defined = {}, {}, {}
    for kind in SETS:
        grams = batch_grams[kind]
        if len(grams) != N_BATCHES:
            raise ValueError("expected all 64 ordered candidate Grams")
        ref_norm2 = grams[0][-1, -1]
        by_batch = [moments(g, weights, scales) for g in grams]
        method_raw = {name: freq @ np.array([b[name]["raw"].mean() for b in by_batch]) for name in weights}
        denom = method_raw["uncorrected"]
        points[kind], intervals[kind], n_defined[kind] = {}, {}, {}
        for name in weights:
            raw = method_raw[name]
            scaled = freq @ np.array([b[name]["scaled"].mean() for b in by_batch])
            ratio = np.divide(raw, denom, out=np.full_like(raw, np.nan), where=denom > 0)
            dot = np.stack([b[name]["dot"] for b in by_batch], axis=1) @ freq.T
            gram = cross_grams[kind][name]
            # For each shuffle separately: ||sum_i f_i g_i||² = f^T G f.
            norm2 = np.einsum("vbi,bi->vb", freq @ gram, freq)
            cos_denom = np.sqrt(np.maximum(norm2, 0.) * ref_norm2)
            cos = np.divide(dot, cos_denom, out=np.full_like(dot, np.nan), where=cos_denom > 0)
            metrics = {"raw_batch_error": raw, "scaled_batch_error": scaled,
                       "raw_over_uncorrected": ratio, "cosine_of_mean": np.clip(cos, -1, 1).mean(0)}
            points[kind][name], intervals[kind][name], n_defined[kind][name] = {}, {}, {}
            for metric, values in metrics.items():
                (points[kind][name][metric], intervals[kind][name][metric],
                 n_defined[kind][name][metric]) = _summary(values)
    return {"seed": seed, "replicates": N_RESAMPLES, "confidence": .95, "parameter_sets": intervals,
            "point_estimates": points, "defined_replicates": n_defined}
