"""Batch-owned gradient maps and exact, disjoint coordinate reductions on a shared SSD."""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np

from .diagnostics import staged_directory
from .full_gradients import aggregate
from .full_model_bootstrap import N_BATCHES, TILE_WIDTH, _tiles, _unique_weights
from .full_model_panel import SETS
from .full_model_vectors import parameter_sets

# Each live puzzle writes at most 1 MiB per block, to a reserved row. A reducer
# streams contiguous blocks of all active rows. Each blob contains several blocks.
BLOCK_COORDS = 262144
BLOB_LIMIT = 1024**3


def _blocks(size, width):
    for lo in range(0, size, width):
        yield lo, min(size, lo + width)


def _write_map_rows(directory, ids, layout, fetch_row):
    size = layout[-1][2]
    n = len(ids)
    per_blob = max(1, BLOB_LIMIT // (max(1, n) * 4 * BLOCK_COORDS))
    nblocks = (size + BLOCK_COORDS-1) // BLOCK_COORDS
    hashes = [hashlib.sha256() for _ in range(nblocks)]
    with staged_directory(directory) as dest, ExitStack() as stack:
        streams, file_sizes = [], []
        if n:
            for i in range(0, nblocks, per_blob):
                path = dest / f"part-{len(streams):04d}.f32"
                f = stack.enter_context(path.open("w+b", buffering=0))
                file_size = n * 4 * (min(size, (i + per_blob)*BLOCK_COORDS) - i*BLOCK_COORDS)
                f.truncate(file_size)
                streams.append(f)
                file_sizes.append(file_size)
        for row_position, row_id in enumerate(ids):
            chunks = fetch_row(row_id)
            for i, ((lo, hi), values) in enumerate(zip(_blocks(size, BLOCK_COORDS), chunks, strict=True)):
                if values.shape != (hi-lo,) or values.dtype != np.float32 or not np.isfinite(values).all():
                    raise ValueError("invalid physical gradient block")
                stream = streams[i // per_blob]
                offset = ((i % per_blob)*BLOCK_COORDS*n + row_position*(hi-lo))*4
                stream.seek(offset)
                view = memoryview(values).cast("B")
                if stream.write(view) != len(view):
                    raise IOError("incomplete gradient block write")
                hashes[i].update(hashlib.sha256(view).digest())
        meta = dict(ids=ids, size=size, block_coords=BLOCK_COORDS, blocks_per_blob=per_blob,
                    blob_bytes=file_sizes, block_row_hashes=[h.hexdigest() for h in hashes] if n else [])
        (dest / "tiles.json").write_text(json.dumps(meta, separators=(",", ":")))


def _file_chunks(path, size):
    data = np.memmap(path, mode="r", dtype=np.float32)
    if data.size != size:
        raise ValueError("input vector size differs from full-model layout")
    for lo, hi in _blocks(size, BLOCK_COORDS):
        yield data[lo:hi]


def write_batch(map_dir, b, paths, layout, n_puzzles):
    ids = sorted(paths)
    if any(x < 0 or x >= n_puzzles for x in ids):
        raise ValueError("puzzle outside the panel")
    _write_map_rows(Path(map_dir)/f"batch-{b}", ids, layout,
                    lambda x: _file_chunks(paths[x], layout[-1][2]))


def write_reference(map_dir, parity, full_f32_path, layout):
    if parity not in ("even", "odd"):
        raise ValueError("invalid reference parity")
    _write_map_rows(Path(map_dir)/f"reference-{parity}", [0], layout,
                    lambda _: _file_chunks(full_f32_path, layout[-1][2]))


def _gradient_chunks(model, groups, layout):
    import torch
    groups = list(groups)
    if not groups or getattr(model, "_maxrl_dtype", "float32") != "float32":
        raise ValueError("expected at least one group under the float32 policy")
    terms = []
    for group in groups:
        if not group:
            continue
        if (len(group) > 8 or any(row.reward != 1 or row.puzzle_id != group[0].puzzle_id for row in group)
                or len({row.sample_id for row in group}) != len(group)):
            raise ValueError("expected distinct kept successes of one puzzle group")
        terms.extend((row, 1 / (len(group) * len(groups))) for row in group)
    try:
        aggregate(model, terms, microbatch=1)
        buffer = np.empty(BLOCK_COORDS, dtype=np.float32)
        pos = 0
        for (name, p), (expected, start, stop) in zip(model.named_parameters(), layout, strict=True):
            if name != expected or start != pos or p.numel() != stop-start or p.dtype != torch.float32:
                raise ValueError("model parameters differ from the registered layout")
            grad = p.grad.detach().reshape(-1) if p.grad is not None else None
            while pos < stop:
                offset = pos % BLOCK_COORDS
                width = min(BLOCK_COORDS-offset, stop-pos)
                target = buffer[offset:offset+width]
                if grad is None:
                    target.fill(0)
                else:
                    target[:] = grad.narrow(0, pos-start, width).cpu().numpy()
                pos += width
                if pos % BLOCK_COORDS == 0:
                    yield buffer
        if pos % BLOCK_COORDS:
            yield buffer[:pos % BLOCK_COORDS]
    finally:
        model.zero_grad(set_to_none=True)


def write_batch_gradients(map_dir, b, model, groups, layout, n_puzzles):
    """Run each nonempty candidate backward once and publish its physical coordinate blocks."""
    ids = sorted(x for x, rows in groups.items() if rows)
    if any(x < 0 or x >= n_puzzles for x in ids):
        raise ValueError("puzzle outside the panel")
    _write_map_rows(Path(map_dir)/f"batch-{b}", ids, layout,
                    lambda x: _gradient_chunks(model, [groups[x]], layout))


def write_reference_gradients(map_dir, parity, model, groups, layout):
    if parity not in ("even", "odd"):
        raise ValueError("invalid reference parity")
    _write_map_rows(Path(map_dir)/f"reference-{parity}", [0], layout,
                    lambda _: _gradient_chunks(model, groups, layout))


class _MapRows:
    def __init__(self, path, size):
        self.path = path
        self.meta = json.loads((path / "tiles.json").read_text())
        self.ids = self.meta["ids"]
        if self.meta["size"] != size or self.meta["block_coords"] != BLOCK_COORDS:
            raise ValueError("incompatible mapped coordinate layout")
        self.blob = None
        self.handle = None

    def read(self, block, width):
        n = len(self.ids)
        if not n:
            return np.empty((0, width), dtype=np.float32)
        blob, local = divmod(block, self.meta["blocks_per_blob"])
        if blob != self.blob:
            self.close()
            path = self.path / f"part-{blob:04d}.f32"
            if path.stat().st_size != self.meta["blob_bytes"][blob]:
                raise IOError("incomplete map blob")
            self.handle = path.open("rb", buffering=0)
            self.blob = blob
        self.handle.seek(local * BLOCK_COORDS * n * 4)
        value = np.empty((n, width), dtype=np.float32)
        if self.handle.readinto(value) != value.nbytes:
            raise IOError("incomplete map read")
        checksum = hashlib.sha256()
        for row in value:
            checksum.update(hashlib.sha256(memoryview(row).cast("B")).digest())
        if checksum.hexdigest() != self.meta["block_row_hashes"][block]:
            raise ValueError("mapped gradient block fingerprint mismatch")
        return value

    def close(self):
        if self.handle is not None:
            self.handle.close()
        self.handle = self.blob = None


def reduce_tiles(map_dirs, layout, weights, n_puzzles, slab, *, device="cpu"):
    """Read each mapped block of this stripe once for primitive, split and all variant Grams."""
    size = layout[-1][2]
    lo, hi = slab
    if not 0 <= lo < hi <= size:
        raise ValueError("invalid reduction stripe")
    sources, refs = {}, {"even": [], "odd": []}
    unique, select = _unique_weights(weights)
    with ExitStack() as stack:
        def source(path):
            reader = _MapRows(path, size)
            stack.callback(reader.close)
            return reader
        for path in map(Path, map_dirs):
            meta = json.loads((path / "map.json").read_text())
            if list(map(list, layout)) != meta["layout"]:
                raise ValueError("parameter layout differs between maps")
            for b in meta["batches"]:
                if b in sources or not 0 <= b < N_BATCHES:
                    raise ValueError("duplicate or invalid mapped batch")
                s = source(path / f"batch-{b}")
                if s.ids != sorted(set(s.ids)) or any(x < 0 or x >= n_puzzles for x in s.ids):
                    raise ValueError("invalid mapped puzzle ids")
                sources[b] = s
            for p, parity in enumerate(("even", "odd")):
                count = sum(b % 2 == p for b in meta["batches"])
                if count:
                    refs[parity].append((count / (N_BATCHES//2), source(path/f"reference-{parity}")))
        if set(sources) != set(range(N_BATCHES)):
            raise ValueError("map directories must cover candidate and reference batches 0 through 63")
        sources = [sources[b] for b in range(N_BATCHES)]
        # A single unused zero slot also handles a panel with no nonempty candidate.
        j = max(1, max(len(s.ids) for s in sources))
        mix = np.zeros((N_BATCHES, len(unique), j), dtype=np.float64)
        for b, s in enumerate(sources):
            mix[b, :, :len(s.ids)] = unique[:, s.ids]
        dims = [(N_BATCHES, j, j), (N_BATCHES, j), (2, 2), (), (len(unique), N_BATCHES, N_BATCHES)]
        totals = {s: [np.zeros(d, dtype=np.float64) for d in dims] for s in SETS}
        use_torch = device != "cpu"
        if use_torch:
            import torch
            mix = torch.as_tensor(mix, device=device)
            totals = {s: [torch.as_tensor(a, device=device) for a in group] for s, group in totals.items()}
        host = np.zeros((N_BATCHES, j, TILE_WIDTH), dtype=np.float32)
        for k in range(lo // BLOCK_COORDS, (hi-1) // BLOCK_COORDS + 1):
            start = k * BLOCK_COORDS
            stop = min(size, start + BLOCK_COORDS)
            width = stop-start
            blocks = [s.read(k, width) for s in sources]
            halves = np.zeros((2, width), dtype=np.float64)
            for p, parity in enumerate(("even", "odd")):
                for weight, r in refs[parity]:
                    halves[p] += weight * r.read(k, width)[0].astype(np.float64)
            for name, a, z in _tiles(layout, TILE_WIDTH, (max(start, lo), min(stop, hi))):
                t = z-a
                for b, block in enumerate(blocks):
                    host[b, :len(block), :t] = block[:, a-start:z-start]
                x = host[:, :, :t]
                h = halves[:, a-start:z-start]
                if use_torch:
                    x = torch.as_tensor(x, device=device, dtype=torch.float64)
                    h = torch.as_tensor(h, device=device, dtype=torch.float64)
                    r = h.mean(0)
                    gram = torch.bmm(x, x.transpose(1, 2))
                    vg = torch.bmm(mix, x).transpose(0, 1).contiguous()
                    method_gram = torch.bmm(vg, vg.transpose(1, 2))
                else:
                    x = x.astype(np.float64)
                    r = h.mean(0)
                    gram = x @ x.transpose(0, 2, 1)
                    vg = (mix @ x).transpose(1, 0, 2)
                    method_gram = vg @ vg.transpose(0, 2, 1)
                vals = (gram, x @ r, h @ h.T, r @ r, method_gram)
                for s in parameter_sets(name):
                    for target, val in zip(totals[s], vals):
                        target += val
        if use_torch:
            totals = {s: [a.cpu().numpy() for a in group] for s, group in totals.items()}
    candidates, dots, splits, norms, cross = {}, {}, {}, {}, {}
    for kind, (gram, dot, split, norm, method_gram) in totals.items():
        candidates[kind] = np.zeros((N_BATCHES, n_puzzles, n_puzzles), dtype=np.float64)
        dots[kind] = np.zeros((N_BATCHES, n_puzzles), dtype=np.float64)
        for b, s in enumerate(sources):
            ids = s.ids
            candidates[kind][b][np.ix_(ids, ids)] = gram[b, :len(ids), :len(ids)]
            dots[kind][b, ids] = dot[b, :len(ids)]
        splits[kind], norms[kind] = split, float(norm)
        cross[kind] = {m: method_gram[idx] for m, idx in select.items()}
    return candidates, dots, splits, norms, cross
