import base64
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from scripts import lag_portable_access as a
from scripts.lag_portable_store import AwsError, Store


class Accounts:
    def __init__(self):
        self.accounts = {
            "hub": "111111111111",
            "one": "222222222222",
            "two": "333333333333",
            "third": "444444444444",
        }
        self.hub = "study-hub-111111111111"
        self.buckets = {
            self.hub: {
                "owner": self.accounts["hub"],
                "objects": {},
                "policy": {
                    "Version": "2012-10-17",
                    "Statement": [
                        {
                            "Sid": "Retain",
                            "Effect": "Deny",
                            "Principal": "*",
                            "Action": "s3:*",
                            "Resource": "arn:aws:s3:::other",
                        }
                    ],
                },
            }
        }
        self.roles = {}
        self.mutex = threading.Lock()

    def cmd(self, obj, service, op, *args, profile=True):
        with self.mutex:
            return self._do(obj, service, op, args)

    def _do(self, obj, service, op, args):
        get = lambda opt: args[args.index(opt) + 1]
        current = self.accounts[obj.config["profile"]]
        if op == "get-caller-identity":
            return {"Account": current, "Arn": f"arn:aws:iam::{current}:root", "UserId": current}
        if op == "assume-role":
            raise AssertionError("Root login cannot assume a role")
        name = get("--bucket") if "--bucket" in args else None
        b = self.buckets.get(name)
        if "--expected-bucket-owner" in args and b and get("--expected-bucket-owner") != b["owner"]:
            raise AwsError(service, op, "AccessDenied")
        if op == "head-bucket":
            if b is None:
                raise AwsError(service, op, "404")
            return {}
        if op == "create-bucket":
            assert b is None
            self.buckets[name] = {"owner": current, "objects": {}}
            return {}
        if op == "get-public-access-block":
            return {
                "PublicAccessBlockConfiguration": {
                    k: True
                    for k in (
                        "BlockPublicAcls",
                        "IgnorePublicAcls",
                        "BlockPublicPolicy",
                        "RestrictPublicBuckets",
                    )
                }
            }
        if op == "get-bucket-policy-status":
            return {"PolicyStatus": {"IsPublic": False}}
        if op == "put-bucket-tagging":
            b["tags"] = json.loads(get("--tagging"))["TagSet"]
            return {}
        if op == "get-bucket-tagging":
            return {"TagSet": b["tags"]}
        if op == "get-bucket-policy":
            if not b or not b.get("policy"):
                raise AwsError(service, op, "NoSuchBucketPolicy")
            return {"Policy": json.dumps(b["policy"])}
        if op == "put-bucket-policy":
            b["policy"] = json.loads(get("--policy"))
            return {}
        if op in ("put-object", "get-object", "head-object", "delete-object"):
            if not b:
                raise AwsError(service, op, "NoSuchBucket")
            k = get("--key")
            rows = b["objects"]
            if op == "put-object":
                if "--if-none-match" in args and k in rows:
                    raise AwsError(service, op, "PreconditionFailed")
                rows[k] = Path(get("--body")).read_bytes()
            elif op == "delete-object":
                rows.pop(k, None)
                return {}
            elif k not in rows:
                raise AwsError(service, op, "404")
            elif op == "get-object":
                Path(args[-1]).write_bytes(rows[k])
            return {"ChecksumSHA256": base64.b64encode(hashlib.sha256(rows[k]).digest()).decode()}
        if op == "list-objects-v2":
            if not b:
                raise AwsError(service, op, "NoSuchBucket")
            prefix = get("--prefix") if "--prefix" in args else ""
            return {"Contents": [{"Key": k} for k in b["objects"] if k.startswith(prefix)]}
        if op == "delete-bucket":
            assert not b["objects"]
            del self.buckets[name]
            return {}
        raise AssertionError(op)

    def cfg(self, profile):
        return a.setup(dict(hub_bucket=self.hub, region="us-east-2", profile=profile))


def test_invitation_and_code_concurrent_approval_cleanup_and_rebind(tmp_path, monkeypatch):
    sim = Accounts()
    monkeypatch.setattr(Store, "command", lambda obj, *args, **kw: sim.cmd(obj, *args, **kw))
    hub = sim.cfg("hub")
    one = sim.cfg("one")
    two = sim.cfg("two")
    state = tmp_path / "admin"
    first = tmp_path / "one"
    second = tmp_path / "two"
    both = a.group(["m3", "a2"])
    single = a.group(["a3"])
    invite = tmp_path / "invite.json"
    a.issue(hub, both, state, invite)
    pending = a.request(one, both, first, invite)
    assert "pairing_code" not in pending
    assert a.status(one, first)["status"] == "awaiting-approval"
    prompt = a.request(two, single, second)
    assert len(prompt["pairing_code"]) == 12
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_work = pool.submit(a.poll, hub, state)
        second_work = pool.submit(a.approve, hub, single, prompt["pairing_code"], state)
        assert first_work.result()["invitations"][0]["status"] == "paired"
        assert second_work.result()["status"] == "paired"
    assert a.poll(hub, state)["invitations"] == []
    assert len(sim.buckets) == 3
    for cfg, path, lanes in [(one, first, both), (two, second, single)]:
        result = a.status(cfg, path)
        assert result["status"] == "paired" and set(result["exchanges"]) == set(lanes)
        assert all("role_arn" not in row for row in result["exchanges"].values())
        assert all(r["healthy"] for r in a.audit(hub, lanes)["roles"])
    assert len(sim.buckets) == 1 and any(
        x["Sid"] == "Retain" for x in sim.buckets[sim.hub]["policy"]["Statement"]
    )
    rows = sim.buckets[sim.hub]["policy"]["Statement"]
    assert len({x["Sid"] for x in rows}) == 13
    # Knowing the public lane is insufficient. A different verified account cannot
    # overwrite a permanently bound kit, even with a new manually supplied code.
    other = a.request(sim.cfg("third"), single, tmp_path / "third")
    with pytest.raises(FileExistsError):
        a.approve(hub, single, other["pairing_code"], state)
    assert a.audit(hub, single)["binding"]["account"] == sim.accounts["two"]


def test_hmac_owner_check_and_role_session_identity(tmp_path, monkeypatch):
    sim = Accounts()
    monkeypatch.setattr(Store, "command", lambda obj, *args, **kw: sim.cmd(obj, *args, **kw))
    lanes = a.group(["a3"])
    cfg = sim.cfg("one")
    response = a.request(cfg, lanes, tmp_path / "participant")
    code = response["pairing_code"]
    bucket = sim.buckets["lag-pair-" + a.label(cfg, lanes, code)[:40]]
    original = bucket["objects"]["request.json"]
    rec = json.loads(original)
    rec["request"]["who"]["account"] = "999999999999"
    bucket["objects"]["request.json"] = json.dumps(rec).encode()
    with pytest.raises(ValueError, match="proof"):
        a.approve(sim.cfg("hub"), lanes, code, tmp_path / "admin")
    bucket["objects"]["request.json"] = original
    bucket["owner"] = "333333333333"
    with pytest.raises(AwsError, match="AccessDenied"):
        a.approve(sim.cfg("hub"), lanes, code, tmp_path / "admin")
    role_id = "AROAABCDEFGH"
    binding = a.verified_identity(
        dict(
            account="123456789012",
            arn="arn:aws:sts::123456789012:assumed-role/Team/session",
            userid=role_id + ":session",
        )
    )
    assert a.trust(binding)["Statement"][0]["Condition"]["StringLike"]["aws:userid"] == role_id + ":*"
    assert a.descriptor(cfg, "a3", binding)["access_mode"] == "direct-bucket"
    assert a.descriptor({**cfg, "enrollment_mode": "iam-role"}, "a3", binding)["access_mode"] == "assume-role"
    grants = a.direct_grants(cfg, "a3", binding)
    assert grants[0]["Condition"]["StringLike"]["aws:userid"] == role_id + ":*"
    assert "s3:prefix" in grants[0]["Condition"]["StringLike"]
    assert all(s["Principal"] == {"AWS": "arn:aws:iam::123456789012:root"} for s in grants)
    perm = a.permission(cfg, "a3")
    write = next(st for st in perm["Statement"] if "s3:PutObject" in st["Action"])
    assert not any(
        "requests" in v or "terminal" in v or "enrolled" in v or "common" in v or "/m3/" in v
        for v in write["Resource"]
    )


def test_scope_covers_runtime_keys_in_their_actual_direction():
    from fnmatch import fnmatchcase

    cfg = Accounts().cfg("one")
    statements = a.permission(cfg, "m3")["Statement"]
    base = f"arn:aws:s3:::{cfg['hub_bucket']}/portable-v1/"
    read = next(s["Resource"] for s in statements if s["Action"] == "s3:GetObject")
    write = next(s["Resource"] for s in statements if "s3:PutObject" in s["Action"])
    ls = next(s["Condition"]["StringLike"]["s3:prefix"] for s in statements if s["Action"] == "s3:ListBucket")
    receiver_readonly = [
        "control/requests/sort-201-C.1.json",
        "control/enrolled.json",
        "control/plan.json",
        "control/terminal.json",
        "artifacts/inputs/setup.json",
        "artifacts/inputs/ready/m3/sort-201-C.json",
    ]
    receiver_publish = [
        "control/registration.json",
        "control/lane-status.json",
        "control/status/sort-201-C.1.json",
        "control/final-export.json",
        "artifacts/outputs/jobs/sort-201-C/steps/000064/metrics.json",
        "artifacts/outputs/jobs/sort-201-C/validation/000016.json",
        "artifacts/outputs/jobs/sort-201-C/sealed/test.json",
        "artifacts/outputs/control/sort-201-C/1/receipt.json",
        "artifacts/outputs/sha256/" + "a" * 64 + ".json",
    ]
    for path in receiver_readonly + receiver_publish:
        key = "lanes/m3/" + path
        assert any(fnmatchcase(base + key, r) for r in read)
        assert any(fnmatchcase("portable-v1/" + key, r) for r in ls)
        assert any(fnmatchcase(base + key, r) for r in write) == (path in receiver_publish)
        assert not any(fnmatchcase(base + "lanes/a3/" + path, r) for r in read + write)
    assert any(fnmatchcase(base + "common/objects/" + "b" * 64, r) for r in read)
    assert not any(fnmatchcase(base + "common/objects/" + "b" * 64, r) for r in write)
    assert any(fnmatchcase("portable-v1/lanes/m3/control/requests/", p) for p in ls)
