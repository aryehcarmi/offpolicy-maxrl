"""Launch a tagged, self-terminating g5 worker using a versioned EC2 launch template."""

import argparse
import base64
import hashlib
import json
import math
import re
import shlex
import subprocess
import tarfile
import tempfile
from functools import partial
from pathlib import Path

from .lag_ops_worker import payload_hash, validate_request


def aws(cfg, *args):
    cmd = [
        cfg.get("aws_cli", "aws"),
        "--profile",
        cfg["profile"],
        "--region",
        cfg["region"],
        "--output",
        "json",
        *args,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=90)
    return json.loads(result.stdout)


def spec(cfg):
    version = str(cfg["template_version"])
    if not version.isdecimal() or int(version) < 1:
        raise ValueError("Freeze the EC2 launch template version")
    template = cfg["launch_template"]
    result = aws(
        cfg,
        "ec2",
        "describe-launch-template-versions",
        "--launch-template-id",
        template,
        "--versions",
        version,
    )
    data = result["LaunchTemplateVersions"][0]["LaunchTemplateData"]
    if data.get("InstanceType") != "g5.xlarge" or not data.get("ImageId"):
        raise ValueError("Launch template must select g5.xlarge and a prepared AMI")
    if any(
        not d["Ebs"].get("DeleteOnTermination") for d in data.get("BlockDeviceMappings", []) if "Ebs" in d
    ):
        raise ValueError("Launch template leaves billable EBS disks after shutdown")
    return {"LaunchTemplateId": template, "Version": version}


# The frozen worker atomically replaces its heartbeat while the AWS CLI may
# reopen the pathname between measuring the content and uploading it. Give
# that single transport operation a stable file with the original basename.
STATUS_UPLOAD_PROXY = """#!/bin/bash
set -eu
if [[ ${1:-} == s3 && ${2:-} == cp && ${3:-} == "$LAG_STATUS_JSON" && ${4:-} == s3://* ]]; then
    snapshot=$(mktemp -d)
    trap 'rm -rf -- "$snapshot"' EXIT
    cp -- "$3" "$snapshot/status.json"
    "$LAG_AWS_CLI" "$1" "$2" "$snapshot/status.json" "${@:4}"
else
    exec "$LAG_AWS_CLI" "$@"
fi
"""


def user_data(cfg, request):
    encoded = base64.b64encode(json.dumps(request).encode()).decode()
    # The pinned AMI provides the integrated checkout and a persistent mounted volume.
    # cloud-init can run once on each of multiple retries, so output includes the attempt.
    repo, root = cfg["repo"], cfg["root"]
    args = [
        str(Path(repo) / ".venv/bin/python"),
        "-m",
        "maxrl.lag_ops_worker",
        "--root",
        root,
        "--repo",
        repo,
        "--payload",
        encoded,
    ]
    if cfg.get("s3_workspace"):
        digest = cfg["source_sha256"]
        if len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
            raise ValueError("Supply the SHA-256 of a staged source tarball")
        artifact = cfg["s3_workspace"].rstrip("/") + "/source-bundles/" + digest + ".tar.gz"
        settings = {k: cfg[k] for k in ("s3_workspace", "root", "repo", "lane")}
        encoded_settings = base64.b64encode(json.dumps(settings).encode()).decode()
        status_file = Path(root) / "control" / request["job"] / str(request["attempt"]) / "status.json"
        # A GPU Linux image with a driver, AWS CLI and Python is sufficient. The
        # experiment environment, sources and artifacts are materialized at boot.
        return "\n".join(
            [
                "#!/bin/bash",
                "set -euo pipefail",
                "trap 'shutdown -h now' EXIT",
                f"shutdown -h +{math.ceil((request['timeout_seconds'] + 120) / 60)}",
                "export PATH=/root/.local/bin:/usr/local/bin:$PATH",
                "if ! command -v aws >/dev/null || ! dpkg-query -W -f='${Status}' python3-venv 2>/dev/null | grep -q 'install ok installed'; then apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y awscli python3-venv; fi",
                "work=$(mktemp -d)",
                'cd "$work"',
                "aws s3 cp --only-show-errors " + shlex.quote(artifact) + " source.tar.gz",
                f"echo '{digest}  source.tar.gz' | sha256sum -c -",
                "mkdir -p " + shlex.quote(repo) + " " + shlex.quote(root),
                # Keep ephemeral packages, local archives and model copies on the DLAMI's
                # provisioned NVMe filesystem when mounted. S3 is the recovery store.
                "if mountpoint -q /opt/dlami/nvme; then",
                "  scratch=$(mktemp -d /opt/dlami/nvme/lag-XXXXXXXX)",
                '  mkdir -p "$scratch/repo" "$scratch/countdown" "$scratch/tmp"',
                '  mount --bind "$scratch/repo" ' + shlex.quote(repo),
                '  mount --bind "$scratch/countdown" ' + shlex.quote(str(Path(root).parent)),
                '  export TMPDIR="$scratch/tmp" UV_CACHE_DIR="$scratch/uv" HF_HOME="$scratch/hf"',
                "  mkdir -p " + shlex.quote(root),
                "fi",
                "tar xzf source.tar.gz -C " + shlex.quote(repo),
                "cd " + shlex.quote(repo),
                "python3 -m venv /opt/lag-uv",
                "/opt/lag-uv/bin/pip install uv==0.13.4",
                "/opt/lag-uv/bin/uv sync --frozen --all-extras --python 3.12.3",
                'export LAG_AWS_CLI="$(command -v aws)"',
                "export LAG_STATUS_JSON=" + shlex.quote(str(status_file)),
                'mkdir "$work/bin"',
                'cat > "$work/bin/aws" <<\'STATUS_UPLOAD_PROXY\'',
                STATUS_UPLOAD_PROXY.rstrip(),
                "STATUS_UPLOAD_PROXY",
                'chmod 700 "$work/bin/aws"',
                'PATH="$work/bin:$PATH" ' + shlex.join(
                    [
                        str(Path(repo) / ".venv/bin/python"),
                        "-m",
                        "maxrl.lag_ops_s3",
                        "--payload",
                        encoded,
                        "--settings",
                        encoded_settings,
                    ]
                ),
                "",
            ]
        )
    return "\n".join(
        [
            "#!/bin/bash",
            "set -eu",
            "trap 'shutdown -h now' EXIT",
            f"shutdown -h +{math.ceil((request['timeout_seconds'] + 120) / 60)}",
            "mountpoint -q " + shlex.quote(cfg["mount"]),
            "cd " + shlex.quote(repo),
            shlex.join(args),
            "",
        ]
    )


def handles(cfg, request):
    token = payload_hash(request)
    data = aws(cfg, "ec2", "describe-instances", "--filters", f"Name=client-token,Values={token}")
    return [i for r in data["Reservations"] for i in r["Instances"]]


def submit(cfg, request):
    existing = handles(cfg, request)
    if existing:
        return {"handle": existing[0]["InstanceId"]}
    quota = aws(
        cfg, "service-quotas", "get-service-quota", "--service-code", "ec2", "--quota-code", "L-DB2E81BA"
    )["Quota"]["Value"]
    data = aws(
        cfg, "ec2", "describe-instances", "--filters",
        "Name=instance-state-name,Values=pending,running,stopping,shutting-down"
    )
    types = [
        i["InstanceType"]
        for r in data["Reservations"]
        for i in r["Instances"]
        if i["InstanceType"].split(".")[0].startswith(("g", "vt"))
        and i.get("InstanceLifecycle", "on-demand") == "on-demand"
    ]
    used = 0
    if types:
        info = aws(cfg, "ec2", "describe-instance-types", "--instance-types", *sorted(set(types)))
        used = sum(
            t["VCpuInfo"]["DefaultVCpus"] * types.count(t["InstanceType"]) for t in info["InstanceTypes"]
        )
    if quota - used < 4:
        return {"deferred": "VcpuLimitExceeded"}
    template = spec(cfg)
    tags = [
        {
            "ResourceType": r,
            "Tags": [{"Key": "Study", "Value": "lag-window-v1"}, {"Key": "Job", "Value": request["job"]}],
        }
        for r in ("instance", "volume")
    ]
    try:
        data = aws(
            cfg, "ec2", "run-instances",
            "--launch-template", json.dumps(template),
            "--count", "1",
            "--instance-initiated-shutdown-behavior", "terminate",
            "--client-token", payload_hash(request),
            "--tag-specifications", json.dumps(tags),
            "--user-data", user_data(cfg, request),
        )
    except subprocess.CalledProcessError as exc:
        message = exc.stderr or ""
        if isinstance(message, bytes):
            message = message.decode(errors="replace")
        rejected = re.search(
            r"An error occurred \((?:(?:Client|Server)\.)?(VcpuLimitExceeded|InsufficientInstanceCapacity)\)"
            r" when calling the RunInstances operation", message
        )
        if rejected:
            return {"deferred": rejected.group(1)}
        raise
    return {"handle": data["Instances"][0]["InstanceId"]}


def verify_recovery(cfg, request, bucket, prefix, get):
    """Validate an S3 checkpoint before a second EC2 attempt on a provider infrastructure fault."""
    from .lag_engine import RunManifest

    key = request["job"]
    manifest = RunManifest(**request["manifest"])
    release = get(f"jobs/{key}/resume.json")
    if release:
        step, slot = release["step"], release["slot"]
        if type(step) is not int or step < 1 or slot not in (0, 1) or release["manifest_key"] != manifest.key:
            raise ValueError("Unrelated recovery marker")
        step_prefix = f"jobs/{key}/steps/{step:06}"
        metrics = get(step_prefix + "/metrics.json")
        checksums = get(step_prefix + "/checkpoint-sha256.json")
        if metrics["checkpoint_id"] != release["checkpoint_id"] or checksums != release["hashes"]:
            raise ValueError("S3 checkpoint metadata mismatch")
        hashes = {f"jobs/{key}/resume-slots/{slot}/{f}": sha for f, sha in checksums.items()}
    else:
        ready = get(f"ready/{cfg['lane']}/{key}.json")
        if not ready or ready["job"] != key or ready["seed"] != manifest.seed:
            return None
        initial = manifest.inputs.get("parent") or manifest.inputs["sampler64"]
        if manifest.arm == "F160":
            initial = str(Path(manifest.inputs["continuation"]) / "steps/000032/checkpoint")
        selected = Path(initial).relative_to(cfg["root"]).as_posix() + "/"
        hashes = {f: h for f, h in ready["files"].items() if f.startswith(selected)}
    if not any(f.endswith((".safetensors", ".bin")) for f in hashes):
        return None
    for f, sha in hashes.items():
        if ".." in Path(f).parts or Path(f).is_absolute() or len(sha) != 64:
            raise ValueError("Invalid S3 checkpoint listing")
        h = aws(
            cfg,
            "s3api",
            "head-object",
            "--bucket",
            bucket,
            "--key",
            f"{prefix}/{f}",
            "--checksum-mode",
            "ENABLED",
        )
        if h.get("ChecksumSHA256") == base64.b64encode(bytes.fromhex(sha)).decode():
            continue
        # A multipart composite checksum does not equal a whole-file SHA-256.
        # Stream only on exceptional recovery, without leaving another copy on disk.
        cmd = [
            cfg.get("aws_cli", "aws"),
            "--profile",
            cfg["profile"],
            "--region",
            cfg["region"],
            "s3",
            "cp",
            f"s3://{bucket}/{prefix}/{f}",
            "-",
            "--only-show-errors",
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
            actual = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
            if proc.wait() or actual != sha:
                raise ValueError("S3 recovery bytes differ from the frozen hashes")
    return payload_hash(hashes)


def status(cfg, request):
    monitor_cfg = {**cfg, "profile": cfg["monitor_profile"]} if cfg.get("monitor_profile") else cfg
    items = handles(monitor_cfg, request)
    result = {}
    if items:
        result.update(
            handle=items[0]["InstanceId"], alive=items[0]["State"]["Name"] in ("running", "pending")
        )
    # Controller maps the same durable EFS directory; only allowlisted operational files are read.
    if cfg.get("s3_workspace"):
        from urllib.parse import urlsplit

        s3 = urlsplit(cfg["s3_workspace"])
        base = s3.path.lstrip("/").rstrip("/")
        with tempfile.TemporaryDirectory() as temp:

            def get(read_cfg, relative):
                key = f"{base}/{relative}"
                desc = aws(
                    read_cfg, "s3api", "list-objects-v2", "--bucket", s3.netloc, "--prefix", key, "--max-keys", "1"
                )
                if not any(x["Key"] == key for x in desc.get("Contents", [])):
                    return None
                path = Path(temp) / "response"
                aws(read_cfg, "s3api", "get-object", "--bucket", s3.netloc, "--key", key, str(path))
                return json.loads(path.read_text())

            for name in ("started", "status", "receipt"):
                rec = get(monitor_cfg, f"control/{request['job']}/{request['attempt']}/{name}.json")
                if rec is not None:
                    result[name] = rec
            if result.get("alive") is False and "receipt" not in result:
                reason = items[0].get("StateReason", {}).get("Code", "")
                if reason in {
                    "Server.InternalError",
                    "Server.InsufficientInstanceCapacity",
                    "Server.InsufficientHostCapacity",
                    "Server.ScheduledStop",
                    "Server.ScheduledShutdown",
                }:
                    result["infrastructure_failure"] = True
                    if request["attempt"] == 1:
                        result["verified_checkpoint"] = verify_recovery(
                            cfg, request, s3.netloc, base, partial(get, cfg)
                        )
        return result
    ctl = Path(cfg["controller_root"]) / "control" / request["job"] / str(request["attempt"])
    for name in ("started", "status", "receipt"):
        if (ctl / (name + ".json")).is_file():
            result[name] = json.loads((ctl / (name + ".json")).read_text())
    return result


def stage_source(cfg):
    import gzip

    from .lag_ops import REPO

    # Package only source and trusted configuration files. No weights, caches, tests,
    # local credentials, results or Git metadata are needed for the worker checkout.
    files = [
        *REPO.glob("src/maxrl/*.py"),
        *REPO.glob("scripts/*.py"),
        *REPO.glob("configs/*.json"),
        REPO / "pyproject.toml",
        REPO / "uv.lock",
        REPO / ".python-version",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "source.tar.gz"
        with (
            source.open("wb") as dest,
            gzip.GzipFile(fileobj=dest, mode="wb", mtime=0, filename="") as gz,
            tarfile.open(fileobj=gz, mode="w") as tar,
        ):
            for f in sorted(files):
                item = tarfile.TarInfo(f.relative_to(REPO).as_posix())
                item.size = f.stat().st_size
                item.mode = 0o644
                with f.open("rb") as inp:
                    tar.addfile(item, inp)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        target = cfg["s3_workspace"].rstrip("/") + "/source-bundles/" + digest + ".tar.gz"
        subprocess.run(
            [
                cfg.get("aws_cli", "aws"),
                "--profile",
                cfg["profile"],
                "--region",
                cfg["region"],
                "s3",
                "cp",
                "--only-show-errors",
                str(source),
                target,
            ],
            check=True,
        )
        return {"source_sha256": digest, "uri": target}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["submit", "status", "stage-source"])
    p.add_argument("--request", type=Path)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    if a.action == "stage-source":
        print(json.dumps(stage_source(cfg)))
        return
    if a.request is None:
        p.error("--request is required for submit or status")
    req = json.loads(a.request.read_text())
    validate_request(req)
    print(json.dumps((submit if a.action == "submit" else status)(cfg, req)))


if __name__ == "__main__":
    main()
