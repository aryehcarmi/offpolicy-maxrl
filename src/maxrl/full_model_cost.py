"""Measure synthetic tile arithmetic and local SSD throughput for the cost projection."""
import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np


def measure(occupied, directory, devices=('cpu', 'cuda'), width=8192):
    import torch
    # One representative tile mixes the nonempty puzzle vectors into 25 unique
    # updates, then forms one 64-batch Gram per update. Include host transfers.
    rng = np.random.default_rng(623)
    basis = rng.standard_normal((64, occupied, width), dtype=np.float32)
    weights = rng.standard_normal((64, 25, occupied))
    samples = {}
    for device in devices:
        durations = []
        for _ in range(3):
            start = time.perf_counter()
            if device == 'cpu':
                mix = np.ascontiguousarray((weights @ basis.astype(np.float64)).transpose(1, 0, 2))
                gram = mix @ mix.transpose(0, 2, 1)
            else:
                b = torch.from_numpy(basis).to(device, torch.float64)
                w = torch.from_numpy(weights).to(device)
                mix = torch.bmm(w, b).transpose(0, 1).contiguous()
                gram = torch.bmm(mix, mix.transpose(1, 2)).cpu().numpy()
            durations.append(time.perf_counter()-start)
        if not np.isfinite(gram).all():
            raise FloatingPointError('Invalid synthetic Gram')
        samples[device] = statistics.median(durations)
    block = rng.bytes(8 * 1024**2)
    size = 32 * len(block)
    with tempfile.TemporaryFile(dir=directory) as f:
        start = time.perf_counter()
        for _ in range(32):
            f.write(block)
        f.flush()
        os.fsync(f.fileno())
        write_seconds = time.perf_counter()-start
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(f.fileno(), 0, size, os.POSIX_FADV_DONTNEED)
        f.seek(0)
        start = time.perf_counter()
        while f.read(len(block)):
            pass
        read_seconds = time.perf_counter()-start
    return dict(tile_width=width, occupied=occupied, fp64_tile_seconds=samples,
                disk_read_bytes_per_second=size/read_seconds, disk_write_bytes_per_second=size/write_seconds)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--occupied', required=True, type=int, choices=range(1,33))
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(measure(args.occupied, args.out.parent), allow_nan=False))
