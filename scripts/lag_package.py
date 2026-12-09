"""Build reproducible publication archives and independently runnable training kits."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlsplit
import zipfile

from maxrl.lag_ops import CAPS
from scripts.lag_portable_access import descriptor, setup

REPO = Path(__file__).resolve().parents[1]
DATA = {
    "src/maxrl/lag_data.py",
    "src/maxrl/lag_sort.py",
    "tests/test_lag_data.py",
    "tests/test_lag_sort.py",
}
PACKAGES = {
    "sampling-and-sorting": (["m3", "a2"], "lag-window-sampling"),
    "orchestration-and-analysis": (["a3"], "lag-window-operations"),
}
ENGINE_COMMIT = "a14171ec59b83a92a8f4a934d971d7fbe94342bc"


def repository_url():
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=REPO, text=True).strip()
    if remote.startswith("git@github.com:"):
        path = remote.removeprefix("git@github.com:")
    else:
        parsed = urlsplit(remote)
        if parsed.scheme not in {"https", "ssh"} or parsed.hostname != "github.com":
            raise ValueError("Set origin to the GitHub repository before building a publication kit")
        path = parsed.path.lstrip("/")
    owner, separator, name = path.partition("/")
    if not separator or not owner or not name or "/" in name:
        raise ValueError("Expected a GitHub origin with an owner and repository name")
    return f"https://github.com/{owner}/{name}"


def pack_json(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()


def archive(output, files):
    sums = {}
    with zipfile.ZipFile(
        output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
    ) as z:
        for name, source in sorted(files.items()):
            content = source.read_bytes() if isinstance(source, Path) else source
            sums[name] = hashlib.sha256(content).hexdigest()
            entry = zipfile.ZipInfo(name, date_time=(2026, 12, 6, 12, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o644 << 16
            entry.compress_type = (
                zipfile.ZIP_STORED
                if name.startswith("vendor/")
                else zipfile.ZIP_DEFLATED
            )
            z.writestr(entry, content, compresslevel=6)
    return sums


def software(repo):
    files = {}
    for glob in (
        "src/maxrl/*.py",
        "scripts/*.py",
        "scripts/lag-kit-*",
        "tests/*.py",
        "configs/*.json",
        "results/midway/**/*",
        "docs/research-log.md",
        "results/matrix/metrics.csv",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
    ):
        for p in repo.glob(glob):
            if (
                p.is_file()
                and "__pycache__" not in p.parts
                and not p.name.startswith(".DS_")
            ):
                files[p.relative_to(repo).as_posix()] = p
    return files


def inputs(work, installers):
    controller = work / "controller"
    cfg = json.loads((controller / "config.json").read_bytes())
    paths = {
        p: Path((controller / f).read_text().strip())
        for p, f in (("modal", "release.path"), ("aws", "aws-release.path"))
    }
    hub = setup(json.loads((controller / "a1.json").read_bytes()))
    hub = {k: hub[k] for k in ("hub_bucket", "hub_account", "region")}
    releases = {"modal": cfg["code_sha256"], "aws": cfg["lanes"]["a1"]["code_sha256"]}
    software_files = software(REPO)
    # Include frozen tests and upstream documents used by the worker image build,
    # plus the host-side portable CLI and orchestration code in its own directory.
    common = {"project/" + name: path for name, path in software_files.items()}
    for provider, release in paths.items():
        common.update(
            {
                "releases/" + releases[provider] + "/" + name: path
                for name, path in software(release).items()
            }
        )
    common.update(
        {
            "workspace/manifests/" + p.name: p
            for p in (work / "manifests").glob("*.json")
        }
    )
    common.update(
        {
            "workspace/inventory/sources.json": work / "inventory/sources.json",
            "toolchain.json": REPO / "scripts/lag-kit-toolchain.json",
            "host-lock.txt": REPO / "scripts/lag-kit-host.txt",
            "run.py": REPO / "scripts/lag_kit_launcher.py",
            "README.md": REPO / "scripts/lag_kit_readme.md",
        }
    )
    for name, sha in json.loads(common["toolchain.json"].read_bytes())["aws"].items():
        path = installers / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(
                f"Bundled AWS installer differs from its frozen SHA-256: {name}"
            )
        common["vendor/" + name] = path
    return cfg, hub, releases, common


def build(work, installers):
    cfg, hub, releases, common = inputs(work, installers)
    hand = work / "handoff"
    # Only explicit experiment source and tests outside the engine commit belong to
    # the publication layer. Common runtime dependencies are supplied separately.
    versioned = set(
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", ENGINE_COMMIT], cwd=REPO, text=True
        ).splitlines()
    )
    new = sorted(
        str(p.relative_to(REPO))
        for prefix in ("scripts/lag", "src/maxrl/lag", "tests/test_lag")
        for p in REPO.glob(prefix + "*")
        if p.is_file() and str(p.relative_to(REPO)) not in versioned
    )
    repository = repository_url()
    checks = {}
    for name, (lanes, branch) in PACKAGES.items():
        source = io.BytesIO()
        selection = (
            sorted(DATA)
            if name == "sampling-and-sorting"
            else [p for p in new if p not in DATA]
        )
        archive(source, {n: REPO / n for n in selection})
        data = source.getvalue()
        source_name = name + ".zip"
        (hand / source_name).write_bytes(data)
        checks[source_name] = hashlib.sha256(data).hexdigest()
        info = dict(
            lanes=lanes,
            caps={k: CAPS[k] for k in lanes},
            hub=hub,
            stores={
                k: {
                    kk: vv
                    for kk, vv in descriptor(hub, k).items()
                    if kk not in ("profile", "aws_cli")
                }
                for k in lanes
            },
            releases=releases,
            engine_commit=ENGINE_COMMIT,
            base_commit=cfg["base_commit"],
            branch=branch,
            repository=repository,
            source_zip=source_name,
            invite_filename=name + "-invitation.json",
        )
        instructions = (
            "# Training kit instructions\n\n"
            "Run commands from this extracted directory on the recipient’s computer. "
            "Place the matching invitation beside run.py if supplied. Follow README.md and run "
            "`python3 run.py start` now (Windows PowerShell with Ubuntu in WSL2: `.\\run.cmd start`). "
            "Have the recipient sign in to their own accounts and confirm available credits. "
            "Use the supplied implementation and follow the experiment specification. "
            "Publish only the assigned source package when authorized.\n"
        )
        kit = {
            **common,
            "kit.json": pack_json(info),
            "run.cmd": b'@echo off\r\nwsl.exe --cd "%~dp0." --exec python3 run.py %*\r\nexit /b %errorlevel%\r\n',
            "AGENTS.md": instructions.encode(),
            "source/" + source_name: data,
        }
        sums = {
            k: hashlib.sha256(v.read_bytes() if isinstance(v, Path) else v).hexdigest()
            for k, v in kit.items()
        }
        kit["CONTENTS.json"] = pack_json(sums)
        kit_name = name + "-run-kit.zip"
        with tempfile.NamedTemporaryFile(dir=hand) as tmp:
            archive(tmp, kit)
            tmp.flush()
            with open(tmp.name, "rb") as f:
                checks[kit_name] = hashlib.file_digest(f, "sha256").hexdigest()
            # Use a separate rename so temporary cleanup is handled by the context.
            import os

            out = Path(tmp.name + ".release")
            try:
                os.link(tmp.name, out)
                out.chmod(0o644)
                out.replace(hand / kit_name)
            finally:
                out.unlink(missing_ok=True)
    (hand / "SHA256SUMS").write_text(
        "".join(f"{h}  {k}\n" for k, h in sorted(checks.items()))
    )
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--installers", type=Path, required=True)
    args = p.parse_args()
    print(
        json.dumps(build(args.workspace.resolve(), args.installers.resolve()), indent=2)
    )
