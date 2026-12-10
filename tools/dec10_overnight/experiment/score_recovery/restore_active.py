"""Carry verified batches forward in an already-running Countdown retry."""
import ctypes
import errno
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from saved_test_batches import PANEL, sha256, verified_batches


def rename_new(source, target):
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise OSError(errno.ENOSYS, "renameat2 unavailable")
    if libc.renameat2(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))


def link_to_original(source, target):
    os.symlink(os.path.relpath(source, target.parent), target)


def publication_method(root):
    # Test the exact mount for atomic publication and refusal to replace a file.
    with tempfile.TemporaryDirectory(dir=root) as temp:
        src, dst = Path(temp)/"source", Path(temp)/"target"
        for publish in (os.link, rename_new, link_to_original):
            src.write_bytes(b"new")
            dst.write_bytes(b"old")
            try:
                publish(src, dst)
            except FileExistsError:
                pass
            except OSError:
                continue
            else:
                raise RuntimeError("Mount would overwrite an existing batch")
            if dst.read_bytes() != b"old":
                raise RuntimeError("No-replace probe changed existing bytes")
            dst.unlink()
            try:
                publish(src, dst)
            except OSError:
                continue
            if dst.read_bytes() == b"new":
                return publish
    raise RuntimeError("No atomic no-replace publication primitive on this mount")


def progress(out):
    beat = json.loads((out/"heartbeat.json").read_bytes())
    if beat["job_id"] != out.name or beat["stage"] != "evaluating-test":
        raise ValueError("Worker is no longer evaluating the registered test")
    offset = int(beat.get("completed_puzzles", 0))
    while offset < 256 and (out/"sealed/test-draws"/f"{offset:06}.jsonl").exists():
        offset += 8
    return offset


def restore(volume, reference, job, handle):
    out = volume/"runs"/job
    receipt = volume/"receipts"/job
    req = json.loads((out/"replay-started.json").read_bytes())
    owner = json.loads((receipt/"worker.json").read_bytes())
    if (req.get("id") != job or owner.get("handle") != handle or owner.get("status") != "running"
            or req != json.loads((receipt/"request.json").read_bytes())):
        raise ValueError("Worker and retry identity disagree")
    # Each task sees the same volume. Confirm this is the actual consumer's container.
    expected = str(receipt/"request.json").encode()
    matching = []
    for proc in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = proc.read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if b"/opt/dec10/replay/worker.py" in args and expected in args:
            matching.append(proc)
    if len(matching) != 1:
        raise RuntimeError("Expected exactly one matching evaluator in this container")
    target_dir = out/"sealed/test-draws"
    audit = out/"live-restored-batches.json"
    if audit.exists():
        return json.loads(audit.read_bytes())
    initial = progress(out)
    batches = verified_batches(req, volume, reference)
    publish = publication_method(target_dir)
    restored = {}
    with tempfile.TemporaryDirectory(dir=target_dir) as temp:
        for offset in sorted(batches, reverse=True):
            src, digest = batches[offset]
            target = target_dir/src.name
            if offset < progress(out) + 16:
                break
            if target.exists():
                continue
            staged = Path(temp)/src.name
            shutil.copyfile(src, staged)
            if sha256(staged) != digest:
                raise ValueError("Archived batch changed during staging")
            # Leave the in-flight and following batch exclusively to the sampler.
            # Descending order keeps this gap open throughout publication.
            if offset < progress(out) + 16:
                break
            try:
                if publish is link_to_original:
                    # The original attempt's files are immutable and retained.
                    # Leave this link in place; never replace a live destination.
                    publish(src, target)
                    if os.readlink(target) != os.path.relpath(src, target.parent):
                        raise RuntimeError("New batch no longer targets its verified source")
                else:
                    publish(staged, target)
            except FileExistsError:
                continue
            if sha256(target) != digest:
                raise ValueError("Published batch failed SHA-256 verification")
            restored[src.name] = digest
    record = dict(id=job, source=req["retry_of"], handle=handle, checkpoint_id=req["checkpoint_id"],
                  panel_sha256=sha256(reference/PANEL[req["action"]][0]), before=initial,
                  restored_puzzles=8*len(restored), hashes=restored)
    with audit.open("x") as f:
        json.dump(record, f, sort_keys=True)
    return record


if __name__ == "__main__":
    result = restore(Path("/overnight"), Path("/opt/dec10/replay/reference"), *sys.argv[1:])
    print(json.dumps(result, sort_keys=True), flush=True)
