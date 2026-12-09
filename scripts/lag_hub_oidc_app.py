"""Private CPU-only Modal function for the study coordinator's time-limited AWS session."""

import base64
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import modal

APP = "lag-window-private-coordinator"
FUNCTION = "issue_session"
ISSUER = "https://oidc.modal.com"
AUDIENCE = "oidc.modal.com"
app = modal.App(APP, tags={"study": "lag-window-v1"})
image = modal.Image.debian_slim(python_version="3.12").apt_install("openssl")
settings = {
    key: os.environ.get(key, "")
    for key in ("LAG_HUB_ROLE_ARN", "LAG_HUB_CERT_SHA256", "LAG_HUB_STS_REGION", "LAG_HUB_EXPIRES")
}


def public_claims(token):
    body = token.split(".")[1]
    data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    keys = (
        "iss",
        "aud",
        "sub",
        "workspace_id",
        "environment_name",
        "app_name",
        "function_name",
        "container_id",
        "app_id",
        "function_id",
    )
    claims = {k: data[k] for k in keys}
    subject = (
        "modal:workspace_id:{workspace_id}:environment_name:{environment_name}:app_name:{app_name}:"
        "function_name:{function_name}:container_id:{container_id}"
    ).format(**claims)
    if (
        claims["iss"] != ISSUER
        or claims["aud"] != AUDIENCE
        or claims["sub"] != subject
        or claims["app_name"] != APP
        or claims["function_name"] != FUNCTION
        or not re.fullmatch(r"ac-[A-Za-z0-9]+", claims["workspace_id"])
        or not re.fullmatch(r"ta-[A-Za-z0-9]+", claims["container_id"])
        or data["exp"] <= time.time()
    ):
        raise ValueError("Unexpected or expired Modal identity claims")
    return claims


@app.function(
    image=image,
    env=settings,
    cpu=0.125,
    memory=128,
    max_containers=1,
    min_containers=0,
    scaledown_window=2,
    timeout=45,
    retries=0,
    restrict_modal_access=True,
)
def issue_session(certificate=None):
    token = os.environ["MODAL_IDENTITY_TOKEN"]
    claims = public_claims(token)
    if certificate is None:
        # Only these public routing fields reach the deployer's terminal.
        return claims
    if time.time() >= int(os.environ["LAG_HUB_EXPIRES"]):
        raise RuntimeError("Study coordinator credential window ended")
    if (
        not isinstance(certificate, bytes)
        or len(certificate) > 10000
        or hashlib.sha256(certificate).hexdigest() != os.environ["LAG_HUB_CERT_SHA256"]
    ):
        raise ValueError("Unrecognized owner certificate")
    region = os.environ["LAG_HUB_STS_REGION"]
    if not re.fullmatch(r"us-[a-z]+-[0-9]", region):
        raise ValueError("Unexpected regional AWS STS endpoint")
    body = urllib.parse.urlencode(
        {
            "Action": "AssumeRoleWithWebIdentity",
            "Version": "2011-06-15",
            "RoleArn": os.environ["LAG_HUB_ROLE_ARN"],
            "RoleSessionName": "lag-window-owner",
            "DurationSeconds": 3600,
            "WebIdentityToken": token,
        }
    ).encode()
    try:
        with urllib.request.urlopen(f"https://sts.{region}.amazonaws.com/", data=body, timeout=15) as resp:
            xml = ET.fromstring(resp.read())
    except urllib.error.HTTPError as err:
        root = ET.fromstring(err.read())
        code = root.findtext(".//{*}Code", default="STSRequestRejected")
        raise RuntimeError(
            "Regional STS rejected OIDC: " + (code if re.fullmatch(r"[A-Za-z0-9_.-]+", code) else "rejected")
        ) from None
    creds = xml.find(".//{*}Credentials")
    if creds is None:
        raise RuntimeError("STS response had no credentials")
    record = {
        "Version": 1,
        **{
            k: creds.findtext("{*}" + k)
            for k in ("AccessKeyId", "SecretAccessKey", "SessionToken", "Expiration")
        },
    }
    if not all(record.values()):
        raise RuntimeError("Incomplete STS response")
    # Modal retains returned function values. Encrypt before returning so only
    # the owner-held private key can decrypt even during this short STS session.
    with tempfile.TemporaryDirectory() as temp:
        cert = Path(temp) / "hub.pem"
        cert.write_bytes(certificate)
        encrypted = subprocess.run(
            [
                "openssl",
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
        )
    return encrypted.stdout
