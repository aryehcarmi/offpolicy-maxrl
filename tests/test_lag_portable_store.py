import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from scripts.lag_portable_store import AwsError, Store, file_digest


def test_disk_transport_and_atomic_claims(tmp_path):
    store = Store({"backend": "disk", "root": tmp_path / "lanes/a2"})
    common = store.common()
    src = tmp_path / "src"
    src.mkdir()
    (src / "file").write_bytes(b"contents" * 1000)
    (src / "nested").mkdir()
    (src / "nested/d").write_bytes(b"binary\0data")
    manifest = common.put_tree("artifacts/block", src)
    assert manifest["files"]["file"] == file_digest(src / "file")
    dest = tmp_path / "receiver"
    assert common.get_tree("artifacts/block", dest) == manifest
    assert common.get_tree("artifacts/block", dest) == manifest
    assert (dest / "nested/d").read_bytes() == b"binary\0data"
    assert len(common.list_keys("artifacts/")) == 3
    with pytest.raises(FileNotFoundError):
        store.read_json("absent")
    with pytest.raises(ValueError):
        store.read_json("../lane-b/secret")
    with pytest.raises(ValueError):
        store.put_file("x", src / "file", "0" * 64)

    def claim(n):
        try:
            store.write_json("claim.json", n)
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(claim, [1, 2])) == [False, True]
    winner = store.read_json("claim.json")
    assert winner in (1, 2)
    store.write_json("claim.json", winner)
    store.write_json("claim.json", 3, immutable=False)
    assert store.read_json("claim.json") == 3
    (store.root / "link").symlink_to(src)
    with pytest.raises(ValueError):
        store.get_file("link/file", dest / "escape")


def test_s3_conditional_writes_and_native_digests(tmp_path, monkeypatch):
    objects = {}
    s = Store({"uri": "s3://study-bucket/portable-v1/lanes/a3"})

    def fake(op, *args):
        get = lambda opt: args[args.index(opt) + 1]
        key = get("--key") if "--key" in args else None
        if op == "head-object":
            if key not in objects:
                raise AwsError("s3api", op, "404")
            digest = hashlib.sha256(objects[key])
            return {"ChecksumSHA256": base64.b64encode(digest.digest()).decode(), "ETag": digest.hexdigest()}
        if op == "put-object":
            data = Path(get("--body")).read_bytes()
            assert get("--checksum-sha256") == base64.b64encode(hashlib.sha256(data).digest()).decode()
            if "--if-none-match" in args and key in objects:
                raise AwsError("s3api", op, "PreconditionFailed")
            if "--if-match" in args and hashlib.sha256(objects[key]).hexdigest() != get("--if-match"):
                raise AwsError("s3api", op, "PreconditionFailed")
            objects[key] = data
            return {}
        if op == "get-object":
            Path(args[-1]).write_bytes(objects[key])
            return {"Metadata": {"sha256": hashlib.sha256(objects[key]).hexdigest()}}
        if op == "list-objects-v2":
            return {"Contents": [{"Key": k} for k in objects if k.startswith(get("--prefix"))]}
        raise AssertionError(op)

    monkeypatch.setattr(s, "_aws", fake)
    assert s.common().uri == "s3://study-bucket/portable-v1/common"
    s.write_json("status/one", {"a": 1})
    s.write_json("status/one", {"a": 1})
    assert s.read_json("status/one") == {"a": 1}
    with pytest.raises(FileExistsError):
        s.write_json("status/one", {"a": 2})
    s.write_json("status/one", {"a": 2}, immutable=False)
    s.replace_json("status/one", {"a": 2}, {"a": 3})
    with pytest.raises(FileExistsError):
        s.replace_json("status/one", {"a": 2}, {"a": 4})
    assert s.read_json("status/one") == {"a": 3}
    assert s.list_keys("status/") == ["status/one"]
    with pytest.raises(FileNotFoundError):
        s.read_json("missing")
    with pytest.raises(ValueError):
        s.get_file("status/one", tmp_path / "bad", "0" * 64)
    assert not (tmp_path / "bad").exists()
