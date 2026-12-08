import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts import lag_hub_oidc as hub


def claims():
    return {
        "iss": hub.ISSUER,
        "aud": hub.AUD,
        "workspace_id": "ac-123",
        "container_id": "ta-456",
        "environment_name": "main",
        "app_name": hub.APP,
        "app_id": "ap-123",
        "function_id": "fu-123",
        "function_name": hub.FUNCTION,
        "sub": f"modal:workspace_id:ac-123:environment_name:main:app_name:{hub.APP}:function_name:{hub.FUNCTION}:container_id:ta-456",
    }


def config(tmp_path):
    return {
        "environment": "main",
        "account": "123456789012",
        "role_arn": "arn:aws:iam::123456789012:role/" + hub.ROLE,
        "bucket": "lag-window-v1-a1-us-east-2-123456789012",
        "private_dir": str(tmp_path),
        "openssl": shutil.which("openssl"),
    }


def test_plan_is_confined_and_expires(tmp_path):
    cfg = config(tmp_path)
    (tmp_path / "certificate.pem").write_bytes(b"cert")
    result = hub.plan(cfg, claims())
    (trust,) = result["trust"]["Statement"]
    subject = trust["Condition"]["StringLike"]["oidc.modal.com:sub"]
    assert subject == claims()["sub"].replace("ta-456", "ta-*")
    assert trust["Condition"]["StringEquals"] == {"oidc.modal.com:aud": "oidc.modal.com"}
    assert trust["Condition"]["DateLessThan"] == {"aws:CurrentTime": hub.EXPIRY}
    rights = result["permissions"]["Statement"]
    (deny,) = [s for s in rights if s["Effect"] == "Deny"]
    assert deny["Action"] == "*" and deny["Condition"]["DateGreaterThanEquals"] == {
        "aws:CurrentTime": hub.EXPIRY
    }
    bucket = "arn:aws:s3:::" + cfg["bucket"]
    actions = {}
    for s in rights:
        if s["Effect"] == "Allow":
            for a in s["Action"] if isinstance(s["Action"], list) else [s["Action"]]:
                actions[a] = s
    assert all(a.startswith("s3:") for a in actions)
    assert actions["s3:PutObject"]["Resource"] == bucket + "/portable-v1/*"
    assert actions["s3:PutBucketPolicy"]["Resource"] == bucket
    assert "arn:aws:s3:::lag-pair-*/request.json" in actions["s3:GetObject"]["Resource"]
    assert all(
        p.startswith(("portable-v1", "lag-window-v1/"))
        for p in actions["s3:ListBucket"]["Condition"]["StringLike"]["s3:prefix"]
    )
    for name in (
        "sub",
        "aud",
        "iss",
        "environment_name",
        "app_name",
        "function_name",
        "app_id",
        "workspace_id",
    ):
        with pytest.raises(ValueError):
            hub.plan(cfg, {**claims(), name: "other"})


def test_concurrent_session_fetches_share_encrypted_cache(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    monkeypatch.setattr(hub, "deadline", lambda: time.time() + 7200)
    key = tmp_path / "decrypt.pem"
    cert = tmp_path / "certificate.pem"
    subprocess.run(
        [
            cfg["openssl"],
            "req",
            "-new",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=study-test",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        capture_output=True,
        check=True,
    )
    record = {
        "Version": 1,
        "AccessKeyId": "fake-key",
        "SecretAccessKey": "test-secret",
        "SessionToken": "test-token",
        "Expiration": datetime.fromtimestamp(time.time() + 3595, UTC).isoformat(),
    }
    blob = subprocess.run(
        [
            cfg["openssl"],
            "cms",
            "-encrypt",
            "-binary",
            "-outform",
            "DER",
            "-aes-256-cbc",
            "-recip",
            str(cert),
            "-keyopt",
            "rsa_padding_mode:oaep",
            "-keyopt",
            "rsa_oaep_md:sha256",
        ],
        input=json.dumps(record).encode(),
        capture_output=True,
        check=True,
    ).stdout
    assert record["SecretAccessKey"].encode() not in blob
    calls = []

    def fetch(*args):
        calls.append(args)
        time.sleep(0.02)
        return blob

    monkeypatch.setattr(hub, "remote", fetch)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: hub.credentials(cfg, Path("state.json")), range(8)))
    assert results == [record] * 8 and len(calls) == 1
    assert (tmp_path / "session.cms").read_bytes() == blob
    assert (tmp_path / "session.cms").stat().st_mode & 0o777 == 0o600
    monkeypatch.setattr(hub, "deadline", lambda: time.time() - 1)
    with pytest.raises(ValueError, match="expired"):
        hub.credentials(cfg, Path("state.json"))
    with pytest.raises(RuntimeError, match="decrypt"):
        hub.decrypt(cfg, b"unknown-ciphertext")


def test_refuses_existing_role_with_another_trust(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    (tmp_path / "certificate.pem").write_bytes(b"cert")
    requested = hub.plan(cfg, claims())
    monkeypatch.setattr(hub, "deadline", lambda: time.time() + 7200)
    calls = []

    def api(cfg, svc, op, *args, **kw):
        calls.append(op)
        if op == "get-open-id-connect-provider":
            return {"Url": hub.ISSUER, "ClientIDList": [hub.AUD]}
        if op == "get-role":
            return {
                "Role": {
                    "Tags": [hub.TAG],
                    "Arn": cfg["role_arn"],
                    "AssumeRolePolicyDocument": {},
                    "MaxSessionDuration": 3600,
                }
            }
        pytest.fail(op)

    monkeypatch.setattr(hub, "aws", api)
    with pytest.raises(ValueError, match="reviewed broker trust"):
        hub.ensure_resources(cfg, requested)
    assert calls == ["get-open-id-connect-provider", "get-role"]
