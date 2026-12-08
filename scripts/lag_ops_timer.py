"""Install the ten-minute macOS supervisor and its independent transfer service."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import plistlib
import subprocess
import sys

from maxrl.lag_ops import REPO, read_json, tick
from maxrl.lag_ops_worker import write_json, utc


def label(root):
    return "org.maxrl.lag-window." + hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:12]


def register(root, action):
    target = f"gui/{os.getuid()}"
    name = label(root) + (".relay" if action == "relay" else "")
    path = Path.home() / "Library/LaunchAgents" / (name + ".plist")
    path.parent.mkdir(parents=True, exist_ok=True)
    log = root / ("relay.log" if action == "relay" else "timer.log")
    plist = {
        "Label": name,
        "ProgramArguments": [sys.executable, "-m", "scripts.lag_ops_timer", action, "--root", str(root)],
        "WorkingDirectory": str(REPO),
        "EnvironmentVariables": {"PATH": os.environ.get("PATH", os.defpath), "PYTHONPATH": str(REPO / "src")},
        "StandardErrorPath": str(log),
        "StandardOutPath": str(log),
    }
    if action == "run":
        plist.update(RunAtLoad=True, StartInterval=600)
    if path.exists() and plistlib.loads(path.read_bytes()) != plist:
        raise ValueError(f"Existing timer {path} has a different checkout or interpreter")
    if not path.exists():
        path.write_bytes(plistlib.dumps(plist, sort_keys=False))
    domain = target + "/" + name
    if subprocess.run(["launchctl", "print", domain], capture_output=True, check=False).returncode:
        subprocess.run(["launchctl", "bootstrap", target, str(path)], check=True)
    return domain


def relay(root):
    with (root / "background-relay.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        path = root / "relay-status.json"
        write_json(path, {"status": "running", "started_at": utc()})
        try:
            subprocess.run(
                [sys.executable, "-m", "scripts.lag_ops_relay", "--root", str(root)], cwd=REPO, check=True
            )
        except Exception as exc:
            write_json(path, {"status": "failed", "at": utc(), "exception": str(exc)})
            raise
        write_json(path, {"status": "complete", "at": utc()})


def remove(root):
    target = f"gui/{os.getuid()}"
    for name in (label(root) + ".relay", label(root)):
        path = Path.home() / "Library/LaunchAgents" / (name + ".plist")
        path.unlink(missing_ok=True)
        subprocess.run(["launchctl", "bootout", target + "/" + name], capture_output=True, check=False)


def supervise(root):
    try:
        config = read_json(root / "config.json")
        summary = tick(root, config, dispatch=True)
        if summary["terminal"]:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.lag_ops_relay",
                    "--root",
                    str(root),
                    "--collect-results",
                    "--final",
                ],
                cwd=REPO,
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "maxrl.lag_analysis",
                    "--controller",
                    str(root),
                    "--jobs",
                    str(root.parent / "jobs"),
                    "--out",
                    str(root.parent / "paper"),
                    "--final",
                ],
                cwd=REPO,
                check=True,
            )
            if any(lane.get("provider") == "exchange" for lane in config["lanes"].values()):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.lag_portable_artifacts",
                        "publish-analysis",
                        "--root",
                        str(root),
                    ],
                    cwd=REPO,
                    check=True,
                )
            summary["paper_export"] = str(root.parent / "paper")
            write_json(root / "summary.json", summary)
        elif config.get("relay"):
            prior = read_json(root / "relay-status.json", {})
            if prior.get("status") == "failed":
                summary["exceptions"].append("Transfer adapter failed: " + prior["exception"])
                write_json(root / "summary.json", summary)
            # launchd coalesces starts on one service label. kickstart without -k
            # never interrupts a long transfer and returns before it finishes.
            domain = register(root, "relay")
            subprocess.run(["launchctl", "kickstart", domain], check=True, capture_output=True)
        enrollment = config.get("portable_enrollment")
        if enrollment and not summary["terminal"]:
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.lag_portable_access",
                        "poll",
                        "--config",
                        str(enrollment["config"]),
                        "--state-dir",
                        str(enrollment["state_dir"]),
                    ],
                    cwd=REPO,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=60,
                )
            except (OSError, KeyError, subprocess.SubprocessError) as exc:
                # Private invitation contents and provider responses stay on the owner host.
                summary["exceptions"].append(f"Owner enrollment poll failed ({type(exc).__name__})")
                write_json(root / "summary.json", summary)
    except Exception as exc:
        summary = read_json(root / "summary.json", {})
        summary.update(exceptions=[f"Controller failure: {exc}"], terminal=False, at=utc())
        write_json(root / "summary.json", summary)
    alerts = summary.get("exceptions", [])
    if alerts != read_json(root / "last-notification.json", []):
        write_json(root / "last-notification.json", alerts)
        if alerts:
            script = 'on run argv\ndisplay notification (item 1 of argv) with title "Lag-window experiments"\nend run'
            subprocess.run(["osascript", "-e", script, "\n".join(alerts[:3])], check=False)
    if summary["terminal"]:
        remove(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["install", "run", "relay", "remove"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "install":
        register(root, "relay")
        domain = register(root, "run")
        subprocess.run(["launchctl", "print", domain], check=True, stdout=subprocess.DEVNULL)
    elif args.action == "remove":
        remove(root)
    elif args.action == "relay":
        relay(root)
    else:
        supervise(root)


if __name__ == "__main__":
    main()
