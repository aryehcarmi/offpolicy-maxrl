"""Pair authenticated AWS identities with private, lane-specific study mailboxes."""

import argparse
import base64
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import time
from pathlib import Path

from scripts.lag_portable_store import AwsError, Store, canonical

GROUPS = (("a2", "m3"), ("a3",))
PREFIX = "portable-v1"
EXCHANGE = "lag-window-portable-v1"
MAX_AGE = 7 * 86400
TAG = {"Key": "Study", "Value": EXCHANGE}


def group(lanes):
    chosen = tuple(sorted(lanes))
    if chosen not in GROUPS:
        raise ValueError("Expected the complete lane set a2 m3 or a3")
    return chosen


def setup(source, profile=None):
    cfg = dict(source)
    uri = cfg.get("s3_workspace") or cfg.get("uri") or ""
    bucket = cfg.get("hub_bucket") or uri.removeprefix("s3://").split("/")[0]
    account = cfg.get("hub_account") or str(bucket).rsplit("-", 1)[-1]
    if not re.fullmatch(r"[0-9]{12}", account) or not re.fullmatch(
        r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket
    ):
        raise ValueError("Missing valid hub_bucket and hub_account in the exchange descriptor")
    return dict(
        hub_bucket=bucket,
        hub_account=account,
        region=cfg.get("region", "us-east-2"),
        aws_cli=cfg.get("aws_cli", "aws"),
        profile=profile or cfg.get("profile", "default"),
        enrollment_mode=cfg.get("enrollment_mode", "bucket"),
    )


def role_name(cfg, lane):
    return f"lag-window-portable-{lane}-{cfg['region']}"


def descriptor(config, lane, binding=None):
    cfg = setup(config)
    if lane not in {x for g in GROUPS for x in g}:
        raise ValueError("Unknown portable lane")
    root = f"s3://{cfg['hub_bucket']}/{PREFIX}"
    return {
        **cfg,
        "uri": f"{root}/lanes/{lane}",
        "common_uri": root + "/common",
        **(
            {"access_mode": "direct-root" if binding and binding["type"] == "root" else "direct-bucket"}
            if cfg["enrollment_mode"] != "iam-role" or (binding and binding["type"] == "root")
            else {
                "access_mode": "assume-role",
                "role_arn": f"arn:aws:iam::{cfg['hub_account']}:role/{role_name(cfg, lane)}",
            }
        ),
    }


def client(cfg):
    return Store({**cfg, "uri": f"s3://{cfg['hub_bucket']}/{PREFIX}/admin"})


def secret_file(path, obj, *, immutable=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(canonical(obj))
            f.flush()
            os.fsync(f.fileno())
            f.close()
            if immutable:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    if json.loads(path.read_bytes()) != obj:
                        raise ValueError(f"Refusing to replace existing state: {path}")
            else:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def identity(aws):
    who = aws.command("sts", "get-caller-identity")
    record = dict(account=who["Account"], arn=who["Arn"], userid=who["UserId"])
    verified_identity(record)
    return record


def verified_identity(record):
    acct, arn, uid = record["account"], record["arn"], record["userid"]
    if not re.fullmatch(r"[0-9]{12}", acct):
        raise ValueError("Invalid AWS account")
    if arn == f"arn:aws:iam::{acct}:root" and uid == acct:
        return {"account": acct, "type": "root", "principal_arn": arn, "id": uid}
    if re.fullmatch(rf"arn:aws:iam::{acct}:user/[A-Za-z0-9+=,.@_/-]+", arn) and re.fullmatch(
        r"AIDA[A-Z0-9]+", uid
    ):
        return {"account": acct, "type": "user", "principal_arn": arn, "id": uid}
    if re.fullmatch(rf"arn:aws:sts::{acct}:assumed-role/[A-Za-z0-9+=,.@_-]+/[A-Za-z0-9+=,.@_-]+", arn):
        role, sep, session = uid.partition(":")
        if re.fullmatch(r"AROA[A-Z0-9]+", role) and sep and session == arn.rsplit("/", 1)[-1]:
            # A stable get-caller-identity role ID is independent of user session names,
            # and also works when the participant cannot call iam:GetRole.
            return {"account": acct, "type": "role", "role_name": arn.split("/")[-2], "id": role}
    raise ValueError("Sign in as an IAM user, root identity or assumed IAM role")


def trust(identity):
    acct = identity["account"]
    cond = (
        {"StringLike": {"aws:userid": identity["id"] + ":*"}}
        if identity["type"] == "role"
        else {"StringEquals": {"aws:PrincipalArn": identity["principal_arn"], "aws:userid": identity["id"]}}
    )
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"AWS": f"arn:aws:iam::{acct}:root"},
                "Action": "sts:AssumeRole",
                "Condition": cond,
            }
        ],
    }


def permission(cfg, lane):
    arn = "arn:aws:s3:::" + cfg["hub_bucket"]
    key = f"{PREFIX}/lanes/{lane}/"
    common = f"{PREFIX}/common/objects/"
    read_paths = [
        "artifacts/inputs/*",
        "control/requests/*",
        "control/enrolled.json",
        "control/terminal.json",
        "control/plan.json",
        "control/registration.json",
        "control/lane-status.json",
        "control/final-export.json",
        "control/status/*",
        "artifacts/outputs/*",
    ]
    write_paths = [
        "control/registration.json",
        "control/lane-status.json",
        "control/final-export.json",
        "control/status/*",
        "artifacts/outputs/*",
    ]
    list_paths = [key + s for s in read_paths] + [common + "*"]
    # A directory listing may end at the prefix or include a trailing slash.
    list_paths += [s[:-2] for s in list_paths if s.endswith("/*")]
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": "s3:ListBucket",
                "Resource": arn,
                "Condition": {"StringLike": {"s3:prefix": list_paths}},
            },
            {"Effect": "Allow", "Action": "s3:GetBucketLocation", "Resource": arn},
            {
                "Effect": "Allow",
                "Action": "s3:GetObject",
                "Resource": [arn + "/" + common + "*"] + [arn + "/" + key + s for s in read_paths],
            },
            {
                "Effect": "Allow",
                "Action": ["s3:PutObject", "s3:AbortMultipartUpload"],
                "Resource": [arn + "/" + key + s for s in write_paths],
            },
        ],
    }


def role_state(aws, cfg, lane):
    name = role_name(cfg, lane)
    try:
        role = aws.command("iam", "get-role", "--role-name", name)["Role"]
    except AwsError as err:
        if err.code == "NoSuchEntity":
            return None
        raise
    tags = {t["Key"]: t["Value"] for t in role.get("Tags", [])}
    if tags.get("Study") != EXCHANGE or tags.get("Lane") != lane or role.get("PermissionsBoundary"):
        raise ValueError("Existing IAM role has unrelated tags or boundary")
    attached = aws.command("iam", "list-attached-role-policies", "--role-name", name)["AttachedPolicies"]
    inline = aws.command("iam", "list-role-policies", "--role-name", name)["PolicyNames"]
    if attached or set(inline) - {"Exchange"}:
        raise ValueError("Unexpected permissions on existing participant role")
    policy = None
    if inline:
        policy = aws.command("iam", "get-role-policy", "--role-name", name, "--policy-name", "Exchange")[
            "PolicyDocument"
        ]
    if policy is not None and policy != permission(cfg, lane):
        raise ValueError("Participant policy differs from expected lane permissions")
    return role["AssumeRolePolicyDocument"], policy


def ensure_role(aws, cfg, lane, binding):
    name = role_name(cfg, lane)
    expected = trust(binding)
    existing = role_state(aws, cfg, lane)
    if existing is None:
        tags = [TAG, {"Key": "Lane", "Value": lane}]
        try:
            aws.command(
                "iam",
                "create-role",
                "--role-name",
                name,
                "--tags",
                json.dumps(tags),
                "--description",
                "Private study artifact exchange",
                "--assume-role-policy-document",
                json.dumps(expected),
            )
        except AwsError as err:
            if err.code != "EntityAlreadyExists":
                raise
            existing = role_state(aws, cfg, lane)
    if existing and existing[0] != expected:
        raise ValueError("Existing role trusts a different participant; refusing to rebind")
    if not existing or existing[1] is None:
        aws.command(
            "iam",
            "put-role-policy",
            "--role-name",
            name,
            "--policy-name",
            "Exchange",
            "--policy-document",
            json.dumps(permission(cfg, lane)),
        )
    if role_state(aws, cfg, lane) != (expected, permission(cfg, lane)):
        raise ValueError("IAM role/policy readback does not match its approved binding")


def public_block(aws, bucket, account):
    block = aws.command(
        "s3api", "get-public-access-block", "--bucket", bucket, "--expected-bucket-owner", account
    )
    if not all(
        block["PublicAccessBlockConfiguration"].get(k)
        for k in ("BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")
    ):
        raise ValueError("The exchange requires a private S3 bucket")


def owner(cfg):
    aws = client(cfg)
    if identity(aws)["account"] != cfg["hub_account"]:
        raise ValueError("Sign in to the exchange owner account")
    public_block(aws, cfg["hub_bucket"], cfg["hub_account"])
    try:
        status = aws.command(
            "s3api",
            "get-bucket-policy-status",
            "--bucket",
            cfg["hub_bucket"],
            "--expected-bucket-owner",
            cfg["hub_account"],
        )
    except AwsError as err:
        if err.code != "NoSuchBucketPolicy":
            raise
    else:
        if status["PolicyStatus"]["IsPublic"]:
            raise ValueError("Exchange bucket policy is public")
    return aws


def valid_secret(code):
    if not (re.fullmatch(r"[A-Z2-7]{12}", code) or re.fullmatch(r"[0-9a-f]{64}", code)):
        raise ValueError("Invalid pairing code or invitation")
    return code


def label(cfg, lanes, code):
    valid_secret(code)
    return hashlib.sha256(
        canonical([EXCHANGE, cfg["hub_account"], cfg["hub_bucket"], cfg["region"], list(lanes), code])
    ).hexdigest()


def issue(cfg, lanes, directory, out):
    owner(cfg)
    if out.exists():
        raise ValueError("Choose a new invitation filename")
    secret = secrets.token_hex(32)
    ticket = {
        "version": 1,
        "hub_account": cfg["hub_account"],
        "hub_bucket": cfg["hub_bucket"],
        "region": cfg["region"],
        "lanes": list(lanes),
        "secret": secret,
        "expires": int(time.time()) + MAX_AGE,
    }
    secret_file(directory / "invitations" / (label(cfg, lanes, secret) + ".json"), ticket)
    secret_file(out, ticket)
    return {"lanes": list(lanes), "invitation": str(out), "expires": ticket["expires"]}


def invitation(cfg, lanes, path):
    ticket = json.loads(Path(path).read_bytes())
    if (
        (ticket["version"], ticket["hub_account"], ticket["hub_bucket"], ticket["region"], ticket["lanes"])
        != (1, cfg["hub_account"], cfg["hub_bucket"], cfg["region"], list(lanes))
        or ticket["expires"] < time.time()
        or not re.fullmatch(r"[0-9a-f]{64}", ticket["secret"])
    ):
        raise ValueError("Expired or incompatible private invitation")
    return ticket["secret"]


def enrollment_policy(cfg, bucket):
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"AWS": f"arn:aws:iam::{cfg['hub_account']}:root"},
                "Action": "s3:GetObject",
                "Resource": f"arn:aws:s3:::{bucket}/request.json",
            }
        ],
    }


def ensure_inbox(cfg, aws, bucket, acct, request):
    args = ["--bucket", bucket, "--expected-bucket-owner", acct]
    new = False
    try:
        aws.command("s3api", "head-bucket", *args)
    except AwsError as err:
        if err.code not in ("404", "NotFound", "NoSuchBucket"):
            raise
        p = (
            ["--create-bucket-configuration", json.dumps({"LocationConstraint": cfg["region"]})]
            if cfg["region"] != "us-east-1"
            else []
        )
        aws.command(
            "s3api", "create-bucket", "--bucket", bucket, "--object-ownership", "BucketOwnerEnforced", *p
        )
        new = True
    tags = [TAG, {"Key": "Purpose", "Value": "private-pairing"}]
    if new:
        aws.command("s3api", "put-bucket-tagging", *args, "--tagging", json.dumps({"TagSet": tags}))
    else:
        current = aws.command("s3api", "get-bucket-tagging", *args)["TagSet"]
        if {tuple(sorted(t.items())) for t in current} != {tuple(sorted(t.items())) for t in tags}:
            raise ValueError("Existing bucket does not belong to this pairing")
    public_block(aws, bucket, acct)
    pol = enrollment_policy(cfg, bucket)
    try:
        existing = json.loads(aws.command("s3api", "get-bucket-policy", *args)["Policy"])
    except AwsError as err:
        if err.code != "NoSuchBucketPolicy":
            raise
        aws.command("s3api", "put-bucket-policy", *args, "--policy", json.dumps(pol))
    else:
        if existing != pol:
            raise ValueError("Private pairing bucket has an unexpected policy")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "request.json"
        path.write_bytes(canonical(request))
        checksum = base64.b64encode(hashlib.sha256(path.read_bytes()).digest()).decode()
        try:
            aws.command(
                "s3api",
                "put-object",
                *args,
                "--key",
                "request.json",
                "--body",
                path,
                "--if-none-match",
                "*",
                "--checksum-sha256",
                checksum,
            )
        except AwsError as err:
            if err.code not in ("412", "PreconditionFailed"):
                raise
            aws.command("s3api", "get-object", *args, "--key", "request.json", path)
            if json.loads(path.read_bytes()) != request:
                raise ValueError("Private pairing record changed")


def request(cfg, lanes, state_path, invite=None):
    aws = client(cfg)
    if state_path.exists():
        state = json.loads(state_path.read_bytes())
        if state["lanes"] != list(lanes) or state["hub_bucket"] != cfg["hub_bucket"]:
            raise ValueError("Different pairing already uses this local state file")
        code = state["code"]
        if invite and code != invitation(cfg, lanes, invite):
            raise ValueError("Use a new state path for another invitation")
    else:
        code = (
            invitation(cfg, lanes, invite)
            if invite
            else base64.b32encode(secrets.token_bytes(8)).decode()[:12]
        )
        who = identity(aws)
        state = {
            "lanes": list(lanes),
            "hub_bucket": cfg["hub_bucket"],
            "code": code,
            "who": who,
            "created": int(time.time()),
            "paired": False,
        }
        secret_file(state_path, state)
    if state["paired"]:
        return {"status": "paired", "lanes": list(lanes)}
    if verified_identity(identity(aws)) != verified_identity(state["who"]):
        raise ValueError("Signed-in AWS identity changed")
    rid = label(cfg, lanes, code)
    body = {
        "version": 1,
        "id": rid,
        "lanes": list(lanes),
        "hub_account": cfg["hub_account"],
        "hub_bucket": cfg["hub_bucket"],
        "region": cfg["region"],
        "who": state["who"],
        "created": state["created"],
    }
    mac = hmac.new(code.encode(), canonical(body), hashlib.sha256).hexdigest()
    ensure_inbox(cfg, aws, "lag-pair-" + rid[:40], state["who"]["account"], {"request": body, "mac": mac})
    return {
        "status": "awaiting-approval",
        "lanes": list(lanes),
        **({"pairing_code": code} if len(code) == 12 else {"invitation_registered": True}),
    }


def fetch_enrollment(aws, cfg, lanes, code):
    rid = label(cfg, lanes, code)
    bucket = "lag-pair-" + rid[:40]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "request.json"
        args = ["--bucket", bucket, "--key", "request.json"]
        try:
            aws.command("s3api", "get-object", *args, path)
        except AwsError as err:
            if err.code in ("404", "NotFound", "NoSuchKey", "NoSuchBucket", "403", "AccessDenied"):
                raise FileNotFoundError("Private pairing request is not available") from None
            raise
        raw = path.read_bytes()
        pair = json.loads(raw)
        body = pair["request"]
        if not hmac.compare_digest(
            hmac.new(code.encode(), canonical(body), hashlib.sha256).hexdigest(), pair["mac"]
        ):
            raise ValueError("Pairing proof does not match the approved code")
        if [body[k] for k in ("version", "id", "lanes", "hub_account", "hub_bucket", "region")] != [
            1,
            rid,
            list(lanes),
            cfg["hub_account"],
            cfg["hub_bucket"],
            cfg["region"],
        ] or not 0 <= time.time() - body["created"] + 300 <= MAX_AGE + 300:
            raise ValueError("Pairing is stale or belongs to another destination")
        binding = verified_identity(body["who"])
        # S3 verifies that the same account named in the pairing actually owns this bucket.
        aws.command("s3api", "get-object", *args, "--expected-bucket-owner", binding["account"], path)
        if path.read_bytes() != raw:
            raise ValueError("Pairing changed during owner verification")
    return binding


def claim(store, lanes, binding):
    # The supported kit groups are disjoint. A single conditional PUT atomically
    # reserves every lane in the kit, including on concurrently polling hub processes.
    slug = "-".join(lanes)
    store.write_json(
        "bindings/" + slug + ".json",
        {"version": 1, "lanes": list(lanes), "identity": binding},
        immutable=True,
    )


def read_bucket_policy(aws, cfg):
    try:
        return json.loads(
            aws.command(
                "s3api",
                "get-bucket-policy",
                "--bucket",
                cfg["hub_bucket"],
                "--expected-bucket-owner",
                cfg["hub_account"],
            )["Policy"]
        )
    except AwsError as exc:
        if exc.code != "NoSuchBucketPolicy":
            raise
        return {"Version": "2012-10-17", "Statement": []}


def direct_grants(cfg, lane, binding):
    # Use the verified account principal with additional stable identity conditions;
    # a fresh enrollment therefore requires no IAM mutations on the coordinator.
    statements = []
    for i, st in enumerate(permission(cfg, lane)["Statement"]):
        cond = {operator: dict(keys) for operator, keys in st.get("Condition", {}).items()}
        for operator, keys in trust(binding)["Statement"][0]["Condition"].items():
            cond.setdefault(operator, {}).update(keys)
        statements.append(
            {
                **st,
                "Condition": cond,
                "Sid": f"LagPortable{lane.upper()}Root{i}",
                "Principal": {"AWS": f"arn:aws:iam::{binding['account']}:root"},
            }
        )
    return statements


def ensure_direct(aws, cfg, lanes, binding):
    policy = read_bucket_policy(aws, cfg)
    statements = policy["Statement"]
    by_id = {s.get("Sid"): s for s in statements}
    added = []
    for lane in lanes:
        for grant in direct_grants(cfg, lane, binding):
            prior = by_id.get(grant["Sid"])
            if prior is not None and prior != grant:
                raise ValueError(
                    "Existing bucket grant differs; refusing to replace another identity or scope"
                )
            if prior is None:
                added.append(grant)
    if added:
        policy = {**policy, "Statement": [*statements, *added]}
        aws.command(
            "s3api",
            "put-bucket-policy",
            "--bucket",
            cfg["hub_bucket"],
            "--expected-bucket-owner",
            cfg["hub_account"],
            "--policy",
            json.dumps(policy),
        )
    if read_bucket_policy(aws, cfg) != policy:
        raise ValueError("Bucket-policy readback differs from the intended merged document")
    public_block(aws, cfg["hub_bucket"], cfg["hub_account"])
    if aws.command(
        "s3api",
        "get-bucket-policy-status",
        "--bucket",
        cfg["hub_bucket"],
        "--expected-bucket-owner",
        cfg["hub_account"],
    )["PolicyStatus"]["IsPublic"]:
        raise ValueError("Bucket-policy status unexpectedly public")


def acknowledgment(lanes, binding):
    return {
        "version": 1,
        "lanes": list(lanes),
        "identity_sha256": hashlib.sha256(canonical(binding)).hexdigest(),
    }


def approve(cfg, lanes, code, directory):
    aws = owner(cfg)
    binding = fetch_enrollment(aws, cfg, lanes, code)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "exchange-policy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        claim(aws, lanes, binding)
        if descriptor(cfg, lanes[0], binding)["access_mode"] != "assume-role":
            ensure_direct(aws, cfg, lanes, binding)
        else:
            for lane in lanes:
                ensure_role(aws, cfg, lane, binding)
        for lane in lanes:
            location = descriptor(cfg, lane, binding)["uri"]
            Store({**cfg, "uri": location}).write_json(
                "control/enrolled.json", acknowledgment(lanes, binding)
            )
    return {
        "status": "paired",
        "lanes": list(lanes),
        "identity": binding,
        "access_mode": descriptor(cfg, lanes[0], binding)["access_mode"],
    }


def poll(cfg, directory):
    results = []
    for path in sorted((directory / "invitations").glob("*.json")):
        ticket = json.loads(path.read_bytes())
        lanes = group(ticket["lanes"])
        done = directory / "approved" / path.name
        if done.is_file():
            continue
        if ticket["expires"] < time.time():
            results.append({"status": "expired", "lanes": list(lanes)})
            continue
        try:
            result = approve(cfg, lanes, invitation(cfg, lanes, path), directory)
        except FileNotFoundError:
            results.append({"status": "waiting", "lanes": list(lanes)})
            continue
        secret_file(done, result)
        results.append(result)
    return {"invitations": results}


def status(cfg, state_path):
    state = json.loads(state_path.read_bytes())
    lanes = group(state["lanes"])
    aws = client(cfg)
    if verified_identity(identity(aws)) != verified_identity(state["who"]):
        raise ValueError("Signed-in AWS identity differs from enrollment")
    binding = verified_identity(state["who"])
    for lane in lanes:
        try:
            store = Store(descriptor(cfg, lane, binding))
            if store.read_json("control/enrolled.json") != acknowledgment(lanes, binding):
                raise ValueError("Hub enrollment acknowledges a different identity or lane set")
            store.list_keys("control/requests/")
        except FileNotFoundError:
            return {"status": "awaiting-approval", "lanes": list(lanes)}
        except AwsError as err:
            if err.code in ("AccessDenied", "AccessDeniedException", "403"):
                return {"status": "awaiting-approval", "lanes": list(lanes)}
            raise
    if not state["paired"]:
        bucket = "lag-pair-" + label(cfg, lanes, state["code"])[:40]
        account = state["who"]["account"]
        args = ["--bucket", bucket, "--expected-bucket-owner", account]
        try:
            keys = aws.command("s3api", "list-objects-v2", *args, "--max-keys", "2")
        except AwsError as err:
            if err.code not in ("NoSuchBucket", "404"):
                raise
        else:
            if {x["Key"] for x in keys.get("Contents", [])} - {"request.json"}:
                raise ValueError("Unexpected contents in private pairing bucket; cleanup stopped")
            if keys.get("Contents"):
                aws.command("s3api", "delete-object", *args, "--key", "request.json")
            aws.command("s3api", "delete-bucket", *args)
        state["paired"] = True
        secret_file(state_path, state, immutable=False)
    return {
        "status": "paired",
        "lanes": list(lanes),
        "exchanges": {lane: descriptor(cfg, lane, binding) for lane in lanes},
    }


def audit(cfg, lanes):
    aws = owner(cfg)
    try:
        binding = aws.read_json("bindings/" + "-".join(lanes) + ".json")["identity"]
    except FileNotFoundError:
        binding = None
    rows = []
    for lane in lanes:
        mode = descriptor(cfg, lane, binding)["access_mode"]
        if not binding and mode != "assume-role":
            rows.append(dict(lane=lane, access_mode=mode, healthy=False, policy=[]))
            continue
        if binding and mode != "assume-role":
            actual = read_bucket_policy(aws, cfg)["Statement"]
            intended = direct_grants(cfg, lane, binding)
            relevant = [
                r for r in actual if str(r.get("Sid", "")).startswith("LagPortable" + lane.upper() + "Root")
            ]
            rows.append(
                dict(
                    lane=lane,
                    access_mode=mode,
                    healthy=all(s in relevant for s in intended) and len(relevant) == len(intended),
                    policy=relevant,
                )
            )
            continue
        state = role_state(aws, cfg, lane)
        healthy = bool(binding and state == (trust(binding), permission(cfg, lane)))
        rows.append(
            dict(
                lane=lane,
                role=descriptor(cfg, lane)["role_arn"],
                healthy=healthy,
                trust=state and state[0],
                policy=state and state[1],
            )
        )
    return {"binding": binding, "roles": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("request", "status", "issue", "poll", "approve", "audit"):
        s = sub.add_parser(action)
        s.add_argument("--config", type=Path, required=True)
        s.add_argument("--profile")
        if action not in ("status", "poll"):
            s.add_argument("--lanes", nargs="+", required=True)
        if action in ("request", "status"):
            s.add_argument("--state", type=Path, required=True)
        if action == "request":
            s.add_argument("--invite", type=Path)
        if action in ("issue", "poll", "approve"):
            s.add_argument("--state-dir", type=Path, required=True)
        if action == "issue":
            s.add_argument("--out", type=Path, required=True)
        if action == "approve":
            s.add_argument("--code", required=True)
    args = p.parse_args()
    cfg = setup(json.loads(args.config.read_text()), args.profile)
    lanes = group(args.lanes) if hasattr(args, "lanes") else None
    if args.action == "issue":
        result = issue(cfg, lanes, args.state_dir, args.out)
    elif args.action == "poll":
        result = poll(cfg, args.state_dir)
    elif args.action == "approve":
        result = approve(cfg, lanes, args.code.strip().upper(), args.state_dir)
        secret_file(
            args.state_dir / "approved" / (label(cfg, lanes, args.code.strip().upper()) + ".json"), result
        )
    elif args.action == "audit":
        result = audit(cfg, lanes)
    elif args.action == "status":
        result = status(cfg, args.state)
    else:
        result = request(cfg, lanes, args.state, args.invite)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
