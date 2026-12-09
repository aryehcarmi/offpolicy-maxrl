"""Entry point copied to run.py at the root of each portable training kit."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "project"
LOCAL = HERE / ".local"
WORK = HERE / "workspace"
ROOT = WORK / "controller"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd(*args, capture=False, **kwargs):
    result = subprocess.run(
        list(map(str, args)), text=True, check=True, capture_output=capture, **kwargs
    )
    return result.stdout if capture else None


def verify():
    for name, expected in read(HERE / "CONTENTS.json").items():
        path = HERE / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Kit file differs from its inventory: {name}")
    print("Kit contents and frozen manifests verified.", flush=True)


@contextmanager
def setup_lock():
    import fcntl

    LOCAL.mkdir(exist_ok=True)
    with (LOCAL / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def toolchain():
    system, machine = platform.system(), platform.machine()
    key = f"{system}-{machine}"
    tools = read(HERE / "toolchain.json")
    if key not in tools["uv"]:
        raise ValueError(
            f"Unsupported host {key}. Use macOS, Linux, or Ubuntu in WSL2 on x86-64 or ARM64."
        )
    toolbin = LOCAL / "bin"
    toolbin.mkdir(parents=True, exist_ok=True)
    uv, aws = toolbin / "uv", toolbin / "aws"
    with tempfile.TemporaryDirectory(dir=LOCAL) as temp:
        tmp = Path(temp)
        if not uv.exists():
            wheel = tmp / "uv.whl"
            url, expected = tools["uv"][key]
            urllib.request.urlretrieve(url, wheel)
            if digest(wheel) != expected:
                raise ValueError("Pinned uv wheel checksum mismatch")
            with zipfile.ZipFile(wheel) as z:
                (member,) = [n for n in z.namelist() if n.endswith(".data/scripts/uv")]
                with z.open(member) as src, (tmp / "uv").open("wb") as out:
                    shutil.copyfileobj(src, out)
            (tmp / "uv").chmod(0o755)
            (tmp / "uv").replace(uv)
        if not aws.exists():
            name = tools["platform_installers"][key]
            installer = HERE / "vendor" / name
            if digest(installer) != tools["aws"][name]:
                raise ValueError("Bundled AWS CLI installer checksum mismatch")
            if system == "Darwin":
                cmd("/usr/sbin/pkgutil", "--expand-full", installer, tmp / "expanded")
                dist = tmp / "expanded/aws-cli.pkg/Payload/aws-cli"
            else:
                cmd("unzip", "-q", installer, "-d", tmp)
                dist = tmp / "aws/dist"
            if not cmd(dist / "aws", "--version", capture=True).startswith(
                "aws-cli/2.43.1 "
            ):
                raise ValueError("Unexpected bundled AWS CLI version")
            target = LOCAL / "aws-cli-2.43.1"
            if not target.exists():
                dist.rename(target)
            aws.symlink_to("../aws-cli-2.43.1/aws")
    return uv, aws


def environment():
    with setup_lock():
        uv, aws = toolchain()
        host = LOCAL / "host"
        py = host / "bin/python"
        if not py.exists():
            cmd(uv, "venv", "--python", "3.12.3", host)
        lock = HERE / "host-lock.txt"
        stamp = host / "installed.sha256"
        if not stamp.is_file() or stamp.read_text() != digest(lock):
            cmd(uv, "pip", "sync", "--python", py, "--require-hashes", lock)
            stamp.write_text(digest(lock))
    env = dict(
        os.environ,
        PATH=os.pathsep.join([str(aws.parent), str(host / "bin"), os.environ["PATH"]]),
        PYTHONPATH=os.pathsep.join([str(PROJECT), str(PROJECT / "src")]),
        AWS_PAGER="",
    )
    if os.environ.get("WSL_DISTRO_NAME") and not env.get("BROWSER"):
        opener = Path("/mnt/c/Windows/System32/rundll32.exe")
        if opener.is_file():
            # A sibling executable also works for SDKs that consult BROWSER.
            browser = LOCAL / "bin" / "open-windows-browser"
            browser.write_text(
                '#!/bin/sh\nexec /mnt/c/Windows/System32/rundll32.exe url.dll,FileProtocolHandler "$1"\n'
            )
            browser.chmod(0o755)
            import shlex

            env["BROWSER"] = shlex.quote(str(browser)) + " %s"
    return py, aws, env


def configure_local(info, profile, aws):
    from maxrl.lag_ops_worker import write_json, code_hash
    from scripts.lag_ops_bind import manifests

    ROOT.mkdir(parents=True, exist_ok=True)
    releases = {k: HERE / "releases" / h for k, h in info["releases"].items()}
    for provider, release in releases.items():
        if code_hash(release) != info["releases"][provider]:
            raise ValueError(f"Invalid frozen {provider} worker release")
    (ROOT / "release.path").write_text(str(releases["modal"]) + "\n")
    (ROOT / "aws-release.path").write_text(str(releases["aws"]) + "\n")
    if not (ROOT / "config.json").exists():
        lanes = {"a1": {"code_sha256": info["releases"]["aws"]}}
        for lane in info["lanes"]:
            lanes[lane] = dict(
                slots=0,
                provider="modal" if lane == "m3" else "aws",
                credit_cap_usd=info["caps"][lane],
                external_commitment_usd=0,
                hourly_usd=1.33 if lane == "m3" else 1.05,
            )
        write_json(
            ROOT / "config.json",
            dict(
                base_commit=info["base_commit"],
                code_sha256=info["releases"]["modal"],
                bindings=manifests(WORK, info["base_commit"]),
                lanes=lanes,
            ),
        )
    if not (ROOT / "relay.json").exists():
        write_json(
            ROOT / "relay.json", {"workspace": str(WORK), "sources": {}, "lanes": {}}
        )
    stores = {
        lane: {**settings, "profile": profile, "aws_cli": str(aws)}
        for lane, settings in info["stores"].items()
    }
    portable = {"lanes": info["lanes"], "stores": stores}
    prior = ROOT / "portable.json"
    if prior.is_file():
        previous = read(prior)
        if all(d.get("profile") == profile for d in previous["stores"].values()):
            return
        if (ROOT / "pair.json").exists():
            raise ValueError(
                "This kit has an enrolled AWS profile. Continue with the original --profile."
            )
    write_json(prior, portable)


def identity(aws, args, env, *, force=False):
    base = [str(aws), "--profile", args.profile, "--region", args.region]
    call = [*base, "sts", "get-caller-identity", "--output", "json"]
    old = subprocess.run(call, capture_output=True, text=True, env=env)
    if force or old.returncode:
        if args.sso:
            configured = subprocess.run(
                [*base, "configure", "get", "sso_session"], capture_output=True, env=env
            )
            legacy = subprocess.run(
                [*base, "configure", "get", "sso_start_url"],
                capture_output=True,
                env=env,
            )
            if configured.returncode and legacy.returncode:
                cmd(*base, "configure", "sso", env=env)
            cmd(*base, "sso", "login", env=env)
        else:
            cmd(*base, "login", *(["--remote"] if args.remote else []), env=env)
        return json.loads(cmd(*call, capture=True, env=env))
    return json.loads(old.stdout)


def publish(info):
    package = HERE / "source" / info["source_zip"]
    with tempfile.TemporaryDirectory() as temp:
        repo = Path(temp) / "repo"
        cmd("git", "clone", "--no-checkout", info["repository"], repo)
        cmd("git", "-C", repo, "switch", "-c", info["branch"], info["engine_commit"])
        with zipfile.ZipFile(package) as z:
            files = z.namelist()
            if any(
                Path(n).is_absolute()
                or ".." in Path(n).parts
                or not n.startswith(("src/", "scripts/", "tests/"))
                for n in files
            ):
                raise ValueError("Unexpected publication path")
            z.extractall(repo)
        cmd("git", "-C", repo, "add", "--", *files)
        tree = cmd("git", "-C", repo, "write-tree", capture=True).strip()
        existing = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "rev-parse",
                "--verify",
                f"refs/remotes/origin/{info['branch']}^{{tree}}",
            ],
            capture_output=True,
            text=True,
        )
        if existing.returncode == 0:
            if existing.stdout.strip() != tree:
                raise ValueError(
                    "Published branch has different contents. Inspect the branch before publication."
                )
            print("Package already published.")
            return
        cmd(
            "git",
            "-C",
            repo,
            "commit",
            "-m",
            f"Add {info['source_zip'][:-4]} for the lag-window study",
        )
        cmd("git", "-C", repo, "push", "origin", f"HEAD:refs/heads/{info['branch']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "verify",
            "setup",
            "login",
            "start",
            "once",
            "status",
            "test",
            "publish",
            "results",
            "analyze",
        ],
    )
    parser.add_argument(
        "--foreground",
        action="store_true",
        help="Keep the ten-minute supervisor attached to this terminal",
    )
    parser.add_argument("--profile", default="lag-window", help="Your own AWS profile")
    parser.add_argument(
        "--region", default="us-east-1", help="AWS region with the approved GPU quota"
    )
    parser.add_argument("--modal-profile", default="lag-window")
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Use browser sign-in on a different device",
    )
    parser.add_argument(
        "--sso", action="store_true", help="Use AWS IAM Identity Center browser login"
    )
    parser.add_argument(
        "--invitation", type=Path, help="Optional private enrollment invitation"
    )
    parser.add_argument(
        "--aws-credit",
        type=float,
        help="Available eligible AWS credit after other commitments",
    )
    parser.add_argument(
        "--modal-credit",
        type=float,
        help="Available eligible Modal credit after other commitments",
    )
    args = parser.parse_args()
    if os.name == "nt":
        raise ValueError(
            "On Windows use run.cmd from the extracted kit with Ubuntu in WSL2."
        )
    info = read(HERE / "kit.json")
    verify()
    if args.command == "verify":
        return
    if args.command == "publish":
        return publish(info)
    if args.command == "status":
        status = ROOT / "portable-summary.json"
        print(status.read_text() if status.exists() else "No local worker summary yet.")
        return
    py, aws, env = environment()
    if sys.executable != str(py):
        os.execve(str(py), [str(py), str(HERE / "run.py"), *sys.argv[1:]], env)
    configure_local(info, args.profile, aws)
    if args.command == "setup":
        print(f"Ready. {cmd(aws, '--version', capture=True).strip()}")
        return
    if args.command == "test":
        files = sorted((PROJECT / "tests").glob("test_lag*.py"))
        return cmd(
            LOCAL / "bin/uv",
            "run",
            "--frozen",
            "--python",
            "3.12.3",
            "--all-extras",
            "--with",
            "modal==1.6.4",
            "python",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            *files,
            cwd=PROJECT,
            env=env,
        )
    if args.command in {"login", "start"}:
        caller = identity(aws, args, env, force=args.command == "login")
        print(f"Signed in to AWS account {caller['Account']}.", flush=True)
    from scripts.lag_kit_actions import account_actions

    return account_actions(args, info, py, aws, env, HERE, ROOT)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
