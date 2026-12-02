"""Concurrent SSD calibration for hashed batch-map writes and coordinate-stripe reads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np


def _write(path, payload, row_bytes, rows_per_block):
    # The map differentiates one puzzle at a time: consecutive writes from that
    # puzzle land one row apart in successive packed coordinate blocks.
    n_rows = len(payload) // row_bytes
    n_blocks = n_rows // rows_per_block
    hashes = [hashlib.sha256() for _ in range(n_blocks)]
    with path.open("w+b", buffering=0) as stream:
        stream.truncate(len(payload))
        for row in range(rows_per_block):
            for b in range(n_blocks):
                pos = (b * rows_per_block + row) * row_bytes
                data = memoryview(payload[pos:pos+row_bytes])
                if os.pwrite(stream.fileno(), data, pos) != row_bytes:
                    raise IOError("short calibration write")
                hashes[b].update(hashlib.sha256(data).digest())
        os.fsync(stream.fileno())
        evicted = False
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(stream.fileno(), 0, len(payload), os.POSIX_FADV_DONTNEED)
                evicted = True
            except OSError:
                pass
    return [h.digest() for h in hashes], evicted


def _read(path, hashes, row_bytes, rows_per_block):
    block = bytearray(row_bytes * rows_per_block)
    with path.open("rb", buffering=0) as stream:
        for expected in hashes:
            if stream.readinto(block) != len(block):
                raise IOError("short calibration read")
            digest = hashlib.sha256()
            for pos in range(0, len(block), row_bytes):
                digest.update(hashlib.sha256(memoryview(block)[pos:pos+row_bytes]).digest())
            if digest.digest() != expected:
                raise IOError("calibration input fingerprint mismatch")


def measure(directory, lanes, *, sizes=(64*1024**2,128*1024**2), row_bytes=1024**2, rows_per_block=8):
    if not 1 <= lanes <= 8 or any(s <= 0 or s % (row_bytes*rows_per_block) for s in sizes):
        raise ValueError("invalid lane count or calibration size")
    records = []
    for n in sorted({min(2, lanes), lanes}):
        for size in sizes:
            with tempfile.TemporaryDirectory(dir=directory) as temp, ThreadPoolExecutor(n) as pool:
                rng = np.random.default_rng(62305 + n + size)
                payloads = [rng.integers(0,256,size=size,dtype=np.uint8) for _ in range(n)]
                paths = [Path(temp) / f"lane-{i}" for i in range(n)]
                start = time.perf_counter()
                receipts = list(pool.map(lambda pair: _write(*pair, row_bytes, rows_per_block),
                                         zip(paths,payloads)))
                write_seconds = time.perf_counter()-start
                del payloads
                start = time.perf_counter()
                list(pool.map(lambda pair: _read(pair[0],pair[1][0],row_bytes,rows_per_block),
                              zip(paths,receipts)))
                read_seconds = time.perf_counter()-start
            records.append(dict(lanes=n, bytes_per_lane=size, write_seconds=write_seconds, read_seconds=read_seconds,
                                cold_read_advice_all_lanes=all(r[1] for r in receipts),
                                write_bytes_per_second=n*size/write_seconds, read_bytes_per_second=n*size/read_seconds))
    chosen = [r for r in records if r["lanes"] == lanes]
    return dict(lanes=lanes, row_bytes=row_bytes, bulk_read_bytes=row_bytes*rows_per_block, sha256_per_row=True,
                aggregate_read_bytes_per_second=min(r["read_bytes_per_second"] for r in chosen),
                aggregate_write_bytes_per_second=min(r["write_bytes_per_second"] for r in chosen),
                measurements=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.directory, args.lanes)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
