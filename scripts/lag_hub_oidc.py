"""Owner-only setup and AWS credential_process for the short-lived portable study coordinator."""

import argparse
import base64
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

APP = "lag-window-private-coordinator"
FUNCTION = "issue_session"
ROLE = "lag-window-portable-hub"
PROFILE = "lag-window-portable-hub"
ISSUER = "https://oidc.modal.com"
AUD = "oidc.modal.com"
EXPIRY = "2026-12-11T04:59:00Z"
TAG = {"Key": "Study", "Value": "lag-window-portable-v1"}
SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[1]


def read(path):
    return json.loads(Path(path).read_bytes())


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def private_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def deadline():
    return datetime.fromisoformat(EXPIRY).timestamp()


def aws(cfg, svc, operation, *args, missing=()):
    cmd = [
        cfg["aws_cli"],
        "--profile",
        cfg["source_profile"],
        "--region",
        cfg["region"],
        "--no-cli-pager",
        "--output",
        "json",
        svc,
        operation,
        *map(str, args),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
    if result.returncode:
        match = re.search(r"\(([^()]+)\) when calling", result.stderr)
        code = match.group(1) if match else f"CLI exit {result.returncode}"
        if code in missing:
            return None
        raise RuntimeError(f"AWS {operation}: {code}")
    return json.loads(result.stdout) if result.stdout.strip() else {}


def initialize(source, state, modal_python, modal_profile, environment, private_dir):
    if time.time() >= deadline():
        raise ValueError("Study window has ended")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", environment) or not re.fullmatch(r"[A-Za-z0-9_-]+", modal_profile):
        raise ValueError("Expected explicit Modal profile and environment names")
    target = read(source)
    bucket = target["s3_workspace"].removeprefix("s3://").split("/")[0]
    account = bucket.rsplit("-", 1)[-1]
    if not re.fullmatch(r"\d{12}", account) or not re.fullmatch(
        r"lag-window-v1-a1-us-[a-z]+-\d-\d{12}", bucket
    ):
        raise ValueError("Use the study's dedicated A1 AWS configuration")
    private = Path(private_dir).expanduser().resolve()
    if any(p in str(private) for p in ("Mobile Documents", "CloudStorage", ".codex/attachments")):
        raise ValueError("Keep the broker's encryption key in local, unsynced storage")
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    if private.stat().st_uid != os.getuid() or private.stat().st_mode & 0o077:
        raise ValueError("Broker key directory must be owned by the current user and mode 0700")
    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("OpenSSL with CMS support is required")
    cfg = {
        "version": 1,
        "account": account,
        "bucket": bucket,
        "region": target["region"],
        "aws_cli": target.get("aws_cli", "aws"),
        "source_profile": target["profile"],
        "profile": PROFILE,
        "private_dir": str(private),
        "openssl": openssl,
        "modal_python": str(Path(modal_python).expanduser().absolute()),
        "modal_profile": modal_profile,
        "environment": environment,
        "role_arn": f"arn:aws:iam::{account}:role/{ROLE}",
        "expires": EXPIRY,
    }
    if aws(cfg, "sts", "get-caller-identity")["Account"] != account:
        raise ValueError("Wrong provisioning account")
    if state.exists() and read(state) != cfg:
        raise ValueError("Broker settings conflict with an existing installation")
    key, cert = private / "decrypt.pem", private / "certificate.pem"
    if key.exists() != cert.exists():
        raise ValueError("Incomplete encryption keypair in the private state directory")
    if not key.exists():
        with tempfile.TemporaryDirectory(dir=private) as tmp:
            paths = [Path(tmp) / name for name in ("key", "cert")]
            subprocess.run(
                [
                    openssl,
                    "req",
                    "-new",
                    "-x509",
                    "-newkey",
                    "rsa:3072",
                    "-nodes",
                    "-days",
                    "7",
                    "-subj",
                    "/CN=lag-window-owner-transport",
                    "-keyout",
                    str(paths[0]),
                    "-out",
                    str(paths[1]),
                ],
                check=True,
                capture_output=True,
            )
            for src, dest in zip(paths, (key, cert), strict=True):
                private_write(dest, src.read_bytes())
    private_write(state, canonical(cfg))
    return cfg


def verified_claims(cfg, c):
    for key, pat in (
        ("workspace_id", r"ac-[A-Za-z0-9]+"),
        ("container_id", r"ta-[A-Za-z0-9]+"),
        ("app_id", r"ap-[A-Za-z0-9]+"),
        ("function_id", r"fu-[A-Za-z0-9]+"),
    ):
        if not re.fullmatch(pat, c.get(key, "")):
            raise ValueError(f"Unrecognized Modal {key}")
    subject = (
        f"modal:workspace_id:{c['workspace_id']}:environment_name:{cfg['environment']}:app_name:{APP}:"
        f"function_name:{FUNCTION}:container_id:{c['container_id']}"
    )
    if [c.get(k) for k in ("iss", "aud", "sub", "environment_name", "app_name", "function_name")] != [
        ISSUER,
        AUD,
        subject,
        cfg["environment"],
        APP,
        FUNCTION,
    ]:
        raise ValueError(
            "Observed Modal routing claims differ from the configured issuer, audience or function"
        )
    return subject.rsplit(":", 1)[0] + ":ta-*"


def plan(cfg, claims):
    sub = verified_claims(cfg, claims)
    provider = f"arn:aws:iam::{cfg['account']}:oidc-provider/{AUD}"
    trust = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Federated": provider},
                "Action": "sts:AssumeRoleWithWebIdentity",
                "Condition": {
                    "StringEquals": {AUD + ":aud": AUD},
                    "StringLike": {AUD + ":sub": sub},
                    "DateLessThan": {"aws:CurrentTime": EXPIRY},
                },
            }
        ],
    }
    bucket = "arn:aws:s3:::" + cfg["bucket"]
    native = ["lag-window-v1/" + g for g in ("jobs/*", "control/*", "banks/*", "ready/*")]
    readable = ["portable-v1/*", *native]
    rights = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "Expired",
                "Effect": "Deny",
                "Action": "*",
                "Resource": "*",
                "Condition": {"DateGreaterThanEquals": {"aws:CurrentTime": EXPIRY}},
            },
            {
                "Effect": "Allow",
                "Action": [
                    "s3:GetBucketLocation",
                    "s3:GetBucketPublicAccessBlock",
                    "s3:GetBucketPolicy",
                    "s3:GetBucketPolicyStatus",
                    "s3:PutBucketPolicy",
                ],
                "Resource": bucket,
            },
            {
                "Effect": "Allow",
                "Action": "s3:ListBucket",
                "Resource": bucket,
                "Condition": {"StringLike": {"s3:prefix": readable + [p[:-2] for p in readable]}},
            },
            {
                "Effect": "Allow",
                "Action": "s3:GetObject",
                "Resource": [bucket + "/" + p for p in readable] + ["arn:aws:s3:::lag-pair-*/request.json"],
            },
            {
                "Effect": "Allow",
                "Action": ["s3:PutObject", "s3:AbortMultipartUpload"],
                "Resource": bucket + "/portable-v1/*",
            },
        ],
    }
    return {
        "version": 1,
        "provider": provider,
        "trust": trust,
        "permissions": rights,
        "role_arn": cfg["role_arn"],
        "observed_deployment": {
            k: claims[k] for k in ("workspace_id", "environment_name", "app_id", "function_id")
        },
        "certificate_sha256": hashlib.sha256(
            (Path(cfg["private_dir"]) / "certificate.pem").read_bytes()
        ).hexdigest(),
    }


def modal_env(cfg):
    return {
        **os.environ,
        "MODAL_PROFILE": cfg["modal_profile"],
        "LAG_HUB_ROLE_ARN": cfg["role_arn"],
        "LAG_HUB_CERT_SHA256": hashlib.sha256(
            (Path(cfg["private_dir"]) / "certificate.pem").read_bytes()
        ).hexdigest(),
        "LAG_HUB_STS_REGION": cfg["region"],
        "LAG_HUB_EXPIRES": str(int(deadline())),
    }


def deploy(cfg):
    cli = Path(cfg["modal_python"]).parent / "modal"
    subprocess.run(
        [str(cli), "deploy", "--env", cfg["environment"], "-m", "scripts.lag_hub_oidc_app"],
        cwd=REPO,
        env=modal_env(cfg),
        check=True,
    )


def invoke(cfg, certificate):
    # This function is run by the Modal SDK's own Python interpreter.
    import modal

    func = modal.Function.from_name(APP, FUNCTION, environment_name=cfg["environment"])
    return func.remote(certificate)


def remote(cfg, state, claims):
    proc = subprocess.run(
        [
            cfg["modal_python"],
            str(SCRIPT),
            "remote-claims" if claims else "remote-envelope",
            "--state",
            str(state),
        ],
        cwd=REPO,
        env=modal_env(cfg),
        check=False,
        capture_output=True,
        timeout=90,
    )
    if proc.returncode:
        error = re.search(rb"Regional STS rejected OIDC: ([A-Za-z0-9_.-]{1,64})", proc.stderr)
        if error:
            raise RuntimeError("Regional STS rejected OIDC: " + error.group(1).decode("ascii"))
        raise RuntimeError("Private Modal broker call failed; check the owner's deployment and Modal login")
    return json.loads(proc.stdout) if claims else base64.b64decode(proc.stdout, validate=True)


def ensure_resources(cfg, r):
    if time.time() >= deadline():
        raise ValueError("Study window has ended")
    item = aws(
        cfg,
        "iam",
        "get-open-id-connect-provider",
        "--open-id-connect-provider-arn",
        r["provider"],
        missing=("NoSuchEntity",),
    )
    if item is None:
        aws(
            cfg,
            "iam",
            "create-open-id-connect-provider",
            "--url",
            ISSUER,
            "--client-id-list",
            AUD,
            "--tags",
            json.dumps([TAG]),
        )
        item = aws(
            cfg, "iam", "get-open-id-connect-provider", "--open-id-connect-provider-arn", r["provider"]
        )
    if item["Url"].removeprefix("https://").rstrip("/") != AUD or AUD not in item["ClientIDList"]:
        raise ValueError(
            "Existing OIDC provider differs from the expected issuer/audience; leaving it unchanged"
        )
    role = aws(cfg, "iam", "get-role", "--role-name", ROLE, missing=("NoSuchEntity",))
    if role is None:
        aws(
            cfg,
            "iam",
            "create-role",
            "--role-name",
            ROLE,
            "--assume-role-policy-document",
            json.dumps(r["trust"]),
            "--description",
            "Time-limited private study exchange coordinator",
            "--max-session-duration",
            "3600",
            "--tags",
            json.dumps([TAG]),
        )
        role = aws(cfg, "iam", "get-role", "--role-name", ROLE)
    info = role["Role"]
    if (
        TAG not in info.get("Tags", [])
        or info["Arn"] != cfg["role_arn"]
        or info["AssumeRolePolicyDocument"] != r["trust"]
        or info["MaxSessionDuration"] != 3600
        or info.get("PermissionsBoundary")
    ):
        raise ValueError("Existing IAM role differs from the reviewed broker trust")
    if aws(cfg, "iam", "list-attached-role-policies", "--role-name", ROLE)["AttachedPolicies"]:
        raise ValueError("The broker has unexpected managed policies")
    names = aws(cfg, "iam", "list-role-policies", "--role-name", ROLE)["PolicyNames"]
    if set(names) - {"PortableExchange"}:
        raise ValueError("The broker has unexpected inline policies")
    if not names:
        aws(
            cfg,
            "iam",
            "put-role-policy",
            "--role-name",
            ROLE,
            "--policy-name",
            "PortableExchange",
            "--policy-document",
            json.dumps(r["permissions"]),
        )
    if (
        aws(cfg, "iam", "get-role-policy", "--role-name", ROLE, "--policy-name", "PortableExchange")[
            "PolicyDocument"
        ]
        != r["permissions"]
    ):
        raise ValueError("Installed IAM permissions differ from the reviewed document")


def decrypt(cfg, blob):
    private = Path(cfg["private_dir"])
    proc = subprocess.run(
        [
            cfg["openssl"],
            "cms",
            "-decrypt",
            "-binary",
            "-inform",
            "DER",
            "-recip",
            str(private / "certificate.pem"),
            "-inkey",
            str(private / "decrypt.pem"),
        ],
        input=blob,
        check=False,
        capture_output=True,
    )
    if proc.returncode:
        raise RuntimeError("Broker response cannot be decrypted by this owner installation")
    rec = json.loads(proc.stdout)
    if (
        set(rec) != {"Version", "AccessKeyId", "SecretAccessKey", "SessionToken", "Expiration"}
        or rec["Version"] != 1
        or not all(rec.values())
    ):
        raise RuntimeError("Incomplete external credential response")
    expires = datetime.fromisoformat(rec["Expiration"]).timestamp()
    if expires > time.time() + 3610:
        raise ValueError("STS response exceeds the configured one-hour lifetime")
    return rec, expires


def credentials(cfg, state):
    if time.time() >= deadline():
        raise ValueError("Study coordinator access has expired")
    private = Path(cfg["private_dir"])
    with (private / "session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache = private / "session.cms"
        if cache.exists():
            try:
                rec, expires = decrypt(cfg, cache.read_bytes())
            except (RuntimeError, ValueError):
                pass  # A fresh encrypted STS session replaces a corrupt cache.
            else:
                if time.time() + 300 < expires:
                    return rec
        blob = remote(cfg, state, False)
        rec, expires = decrypt(cfg, blob)
        if time.time() + 300 >= expires:
            raise ValueError("STS credentials are too close to expiration")
        private_write(cache, blob)
        return rec


def install_profile(cfg, state):
    def quoted(word):
        return '"' + str(word).replace("\\", "\\\\").replace('"', '\\"') + '"'

    command = " ".join(
        map(
            quoted,
            (
                str(Path(sys.executable).absolute()),
                str(SCRIPT),
                "credentials",
                "--state",
                str(state.resolve()),
            ),
        )
    )
    profiles = subprocess.check_output([cfg["aws_cli"], "configure", "list-profiles"], text=True).splitlines()
    if cfg["profile"] in profiles:
        old = subprocess.run(
            [cfg["aws_cli"], "configure", "get", "credential_process", "--profile", cfg["profile"]],
            check=False,
            capture_output=True,
            text=True,
        )
        if old.stdout.strip() != command:
            raise ValueError("AWS named profile is already used for another provider")
    for k, v in (("credential_process", command), ("region", cfg["region"]), ("output", "json")):
        subprocess.run([cfg["aws_cli"], "configure", "set", k, v, "--profile", cfg["profile"]], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=[
            "init",
            "deploy",
            "plan",
            "install",
            "verify",
            "credentials",
            "remote-claims",
            "remote-envelope",
        ],
    )
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--aws-config", type=Path)
    p.add_argument("--modal-python", default=str(Path.home() / ".local/share/uv/tools/modal/bin/python"))
    p.add_argument("--modal-profile", default="acarmi")
    p.add_argument("--env", default="main")
    p.add_argument(
        "--private-dir", type=Path, default=Path.home() / ".local/state/lag-window-v1/private-broker"
    )
    p.add_argument("--expect-plan-sha256")
    args = p.parse_args()
    if args.action == "init":
        if not args.aws_config:
            p.error("init requires --aws-config")
        cfg = initialize(
            args.aws_config, args.state, args.modal_python, args.modal_profile, args.env, args.private_dir
        )
        print(json.dumps({"state": str(args.state), "profile": cfg["profile"], "expires": EXPIRY}))
        return
    cfg = read(args.state)
    if args.action == "deploy":
        deploy(cfg)
    elif args.action == "remote-claims":
        print(json.dumps(invoke(cfg, None)))
    elif args.action == "remote-envelope":
        cert = (Path(cfg["private_dir"]) / "certificate.pem").read_bytes()
        sys.stdout.buffer.write(base64.b64encode(invoke(cfg, cert)))
    elif args.action == "credentials":
        if sys.stdout.isatty():
            raise ValueError("Use the named AWS profile to verify identity")
        sys.stdout.buffer.write(canonical(credentials(cfg, args.state)))
    elif args.action in ("plan", "install"):
        reviewed = plan(cfg, remote(cfg, args.state, True))
        digest = hashlib.sha256(canonical(reviewed)).hexdigest()
        if args.action == "plan":
            print(json.dumps({"plan_sha256": digest, "plan": reviewed}, indent=2))
            return
        if args.expect_plan_sha256 != digest:
            raise ValueError("Recheck the plan digest for the observed private deployment")
        ensure_resources(cfg, reviewed)
        install_profile(cfg, args.state)
        print(json.dumps({"profile": cfg["profile"], "expires": EXPIRY, "plan_sha256": digest}))
    else:
        result = aws({**cfg, "source_profile": cfg["profile"]}, "sts", "get-caller-identity")
        expected = f"arn:aws:sts::{cfg['account']}:assumed-role/{ROLE}/lag-window-owner"
        if result["Arn"] != expected:
            raise ValueError("Credential process resolved an unexpected AWS identity")
        print(
            json.dumps(
                {"active": True, "role": cfg["role_arn"], "expires": EXPIRY, "profile": cfg["profile"]}
            )
        )


if __name__ == "__main__":
    main()
