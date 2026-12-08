"""Exercise the EC2 checkpoint transport without cloud access."""

import fnmatch
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest

from maxrl import lag_ops_s3 as s3
from maxrl.lag_engine import RunManifest


def test_atomic_two_slot_upload_and_latest_complete_recovery(tmp_path, monkeypatch):
    base = "s3://test/study"
    objects = tmp_path / "s3"
    root = tmp_path / "ec2"
    key = "cd-105-C"
    job = root / "jobs" / key
    job.mkdir(parents=True)
    spec = RunManifest("countdown", "C", 105, "b" * 40, {})
    (job / "manifest.json").write_text(json.dumps(asdict(spec)))
    cfg = {"root": str(root), "s3_workspace": base}

    def loc(k):
        return objects / k[len(base) + 1 :] if str(k).startswith(base + "/") else Path(k)

    def copy(action, source, target, *opts):
        src, dst = loc(source), loc(target)
        if action == "sync" or "--recursive" in opts:
            dst.mkdir(parents=True, exist_ok=True)
            for f in src.rglob("*"):
                if not f.is_file():
                    continue
                rel = f.relative_to(src)
                included = True
                for i, t in enumerate(opts):
                    if t in ("--exclude", "--include") and fnmatch.fnmatch(rel.as_posix(), opts[i + 1]):
                        included = t == "--include"
                if included:
                    (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dst / rel)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

    monkeypatch.setattr(s3, "transfer", copy)

    def put(base, rel, path, expected):
        assert s3.file_digest(path) == expected
        copy("cp", path, s3.uri(base, rel))

    monkeypatch.setattr(s3, "put_checkpoint_object", put)
    monkeypatch.setattr(s3, "remote_key_exists", lambda b, rel: (objects / rel).exists())

    def step(i):
        d = job / "steps" / f"{i:06}"
        m = d / "checkpoint"
        m.mkdir(parents=True)
        (m / "model.safetensors").write_bytes(bytes([i]) * 15)
        (d / "metrics.json").write_text(json.dumps(dict(step=i, manifest_key=spec.key, checkpoint_id=str(i))))
        (d / "checkpoint-sha256.json").write_text(json.dumps(s3.forest(m)))
        return m

    model = step(1)
    s3.sync_outputs(cfg, key, 1)
    shutil.rmtree(model)
    model = step(2)
    s3.sync_outputs(cfg, key, 1)
    shutil.rmtree(model)
    model = step(3)

    # A failed transmission of step 3 must leave the previous marker usable.
    def fail(action, source, target, *opts):
        if str(target).endswith("resume.json"):
            raise RuntimeError("interruption")
        return copy(action, source, target, *opts)

    monkeypatch.setattr(s3, "transfer", fail)
    with pytest.raises(RuntimeError, match="interruption"):
        s3.sync_outputs(cfg, key, 1)
    replica = tmp_path / "replacement"
    recovery = {"root": str(replica), "s3_workspace": base}
    monkeypatch.setattr(s3, "transfer", copy)
    s3.restore_attempt(recovery, dict(job=key, manifest=asdict(spec)))
    restored = replica / "jobs" / key / "steps"
    assert sorted(p.name for p in restored.iterdir()) == ["000001", "000002"]
    assert list(restored.rglob("model.safetensors")) == [
        restored / "000002" / "checkpoint" / "model.safetensors"
    ]
    assert (restored / "000002" / "checkpoint" / "model.safetensors").read_bytes() == bytes([2]) * 15
    remote = objects / "jobs" / key
    assert not list((remote / "steps").rglob("model.safetensors"))
    assert len(list((remote / "resume-slots").rglob("model.safetensors"))) == 2
    (job / "complete.json").write_text("{}")
    s3.sync_outputs(cfg, key, 1, True)
    assert (remote / "steps" / "000003" / "checkpoint" / "model.safetensors").read_bytes() == bytes([3]) * 15
