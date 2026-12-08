"""Connect a local training kit to its private exchange and verified provider slots."""

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import fcntl
import json
import math
import sys
import time
from pathlib import Path
import subprocess


def execute(py, env, project, module, *args):
    subprocess.run(
        [str(py), "-m", module, *map(str, args)], cwd=project, env=env, check=True
    )


def modal_login(py, name, env):
    cli = Path(py).parent / "modal"
    check = subprocess.run(
        [str(cli), "profile", "list", "--json"], env=env, capture_output=True, text=True
    )
    profiles = json.loads(check.stdout) if check.returncode == 0 else []
    if not any(p["name"] == name for p in profiles):
        subprocess.run(
            [str(cli), "token", "new", "--profile", name, "--no-activate"],
            check=True,
            env=env,
        )
    return cli


def credit_declaration(args, root, lane):
    provider = "Modal" if lane == "m3" else "AWS"
    amount = args.modal_credit if lane == "m3" else args.aws_credit
    previous = root / "noon" / (lane + ".json")
    if amount is None and previous.exists():
        amount = json.loads(previous.read_bytes()).get("declared_credit_usd")
    if amount is None:
        amount = input(f"Uncommitted eligible {provider} credit in USD for {lane}: ")
    amount = float(amount)
    if not math.isfinite(amount) or amount < 0:
        raise ValueError(f"{provider} credit must be finite and nonnegative")
    return amount


def record_unavailable(root, lane, amount, error):
    from maxrl.lag_ops_worker import utc, write_json
    from scripts.lag_ops_join import locked, release_binding

    path = root / "noon" / (lane + ".json")
    try:
        with (
            locked(path.parent / ("." + lane + ".lock"), nonblocking=True),
            locked(root / "controller.lock"),
        ):
            previous = json.loads(path.read_bytes()) if path.exists() else {}
            if previous.get("status") in ("verified", "unavailable"):
                return
            config = json.loads((root / "config.json").read_bytes())
            write_json(
                path,
                dict(
                    lane=lane,
                    slots=0,
                    status="unavailable",
                    verified_at=utc(),
                    code_sha256=release_binding(root, config, lane)[1],
                    credit_cap_usd=0,
                    external_commitment_usd=0,
                    declared_credit_usd=amount,
                    error=str(error),
                ),
            )
    except BlockingIOError:
        # Another process still owns the provider probe and will publish its receipt.
        return


def register_lanes(args, info, py, aws, env, project, root, enroll=None):
    authorized = Future()
    declarations = {}
    for lane in info["lanes"]:
        try:
            declarations[lane] = (credit_declaration(args, root, lane), None)
        except (ValueError, EOFError) as exc:
            declarations[lane] = (None, exc)

    def join(lane):
        amount, error = declarations[lane]
        try:
            if error is not None:
                raise error
            if amount == 0:
                raise ValueError("No eligible credit declared")
            modal = lane == "m3"
            if modal:
                modal_login(py, args.modal_profile, env)
            authorized.result()
            while True:
                try:
                    execute(
                        py,
                        env,
                        project,
                        "scripts.lag_portable_artifacts",
                        "recipient",
                        "--config",
                        root / "portable.json",
                        "--lane",
                        lane,
                        "--job",
                        "setup",
                        "--direction",
                        "install",
                    )
                    break
                except subprocess.CalledProcessError as exc:
                    if exc.returncode != 75:
                        raise
                    # An enrolled lane may be waiting for its first frozen input publication.
                    time.sleep(20)
            execute(
                py,
                env,
                project,
                "scripts.lag_ops_join",
                "--lane",
                lane,
                "--root",
                root,
                "--credit-usd",
                amount,
                "--profile",
                args.modal_profile if modal else args.profile,
                "--region",
                args.region,
                "--aws-cli",
                aws,
                "--modal-cli",
                Path(py).parent / "modal",
                "--modal-python",
                py,
                "--split",
                root.parent / "data/manifest.json",
            )
        except (
            ValueError,
            EOFError,
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
        ) as exc:
            record_unavailable(root, lane, amount, exc)
            return str(exc)
        return None

    errors = {}
    with ThreadPoolExecutor(max_workers=len(declarations)) as pool:
        pending = {pool.submit(join, lane): lane for lane in declarations}
        try:
            if enroll is not None:
                enroll()
        except BaseException:
            authorized.cancel()
            raise
        authorized.set_result(None)
        while pending:
            done, _ = wait(pending, timeout=600, return_when=FIRST_COMPLETED)
            for future in done:
                lane = pending.pop(future)
                try:
                    error = future.result()
                except (OSError, ValueError, RuntimeError) as exc:
                    error = str(exc)
                if error is not None:
                    errors[lane] = error
            # Checks continue independently. A ready provider can accept work
            # while the other browser login or capacity check is still open.
            execute(
                py, env, project, "scripts.lag_portable_control", "once", "--root", root
            )
    return errors


def account_actions(args, info, py, aws, env, here, root):
    from maxrl.lag_ops_worker import write_json

    project = here / "project"
    workspace = root.parent
    hub = root / "enrollment.json"
    write_json(hub, {**info["hub"], "profile": args.profile, "aws_cli": str(aws)})
    from scripts.lag_portable_access import MAX_AGE, group, request, setup, status

    cfg = setup(json.loads(hub.read_text()), args.profile)
    state = root / "pair.json"
    if args.command in {"login", "start"}:
        candidates = (
            here / "invitation.json",
            here / info["invite_filename"],
            here.parent / info["invite_filename"],
        )
        invitation = args.invitation or next(
            (p for p in candidates if p.is_file()), None
        )
        entry = request(cfg, group(info["lanes"]), state, invitation)
        if entry.get("pairing_code"):
            print(
                "For private access, give this one-time pairing code to the study coordinator in the existing chat:",
                entry["pairing_code"],
                flush=True,
            )
        elif entry.get("invitation_registered"):
            print(
                "Private invitation registered. Enrollment will complete on the next ten-minute check.",
                flush=True,
            )

        if args.command == "login":
            if "m3" in info["lanes"]:
                try:
                    modal_login(py, args.modal_profile, env)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    print(
                        f"Modal sign-in needs attention and will retry during start: {exc}",
                        flush=True,
                    )
            return
    if args.command == "analyze":
        final = workspace / "final"
        if not (final / "historical/metrics.csv").is_file():
            raise ValueError("Run results to download the verified final inputs first.")
        return execute(
            py,
            env,
            project,
            "maxrl.lag_analysis",
            "--jobs",
            final / "jobs",
            "--controller",
            final / "controller",
            "--metrics",
            final / "historical/metrics.csv",
            "--out",
            workspace / "reproduced",
            "--final",
        )
    if args.command == "results":
        if "a3" not in info["lanes"]:
            raise ValueError("The global report is delivered to the analysis kit.")
        return execute(
            py,
            env,
            project,
            "scripts.lag_portable_artifacts",
            "fetch-analysis",
            "--config",
            root / "portable.json",
            "--lane",
            "a3",
            "--out",
            workspace / "final",
        )
    if args.command == "once":
        return execute(
            py, env, project, "scripts.lag_portable_control", "once", "--root", root
        )

    def enroll():
        waiting = False
        while True:
            paired = status(cfg, state)
            if paired["status"] == "paired":
                write_json(
                    root / "portable.json",
                    {"lanes": info["lanes"], "stores": paired["exchanges"]},
                )
                return
            if paired["status"] != "awaiting-approval":
                raise ValueError(f"Unexpected enrollment status: {paired['status']}")
            expires = json.loads(state.read_bytes())["created"] + MAX_AGE
            if invitation:
                expires = min(expires, json.loads(invitation.read_bytes())["expires"])
            if time.time() >= expires:
                raise ValueError(
                    "Private enrollment expired. A fresh pairing is required."
                )
            if not waiting:
                print(
                    "Waiting for private enrollment approval. Keep this command running to start automatically.",
                    flush=True,
                )
                waiting = True
            time.sleep(20)

    errors = register_lanes(args, info, py, aws, env, project, root, enroll=enroll)
    if errors:
        print(
            "Provider checks need attention. "
            + ", ".join(f"{k}: {v}" for k, v in errors.items()),
            flush=True,
        )
        if len(errors) == len(info["lanes"]):
            raise RuntimeError("Resolve the reported checks, then rerun start.")
    if args.foreground:
        return supervise(root)
    # Start a non-agent process independent of the terminal or calling agent.
    with (root / "supervisor.log").open("a") as log:
        child = subprocess.Popen(
            [str(py), "-m", "scripts.lag_kit_actions", str(root)],
            cwd=project,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    print(
        f"Local supervisor launched (PID {child.pid}). Use python3 run.py status to see the latest check."
    )


def awaiting_late_plan(root):
    from datetime import datetime, timedelta
    from maxrl.lag_ops import CUTOFF, NOON, read_json

    # A fresh capacity report can reach the exchange one controller poll
    # before the replacement for a previously empty queue.
    summary = read_json(root / "portable-summary.json", {})
    if summary.get("final") != {"a3": True} or summary.get("jobs"):
        return False
    receipt = read_json(root / "noon/a3.json", {})
    if receipt.get("status") != "verified" or not receipt.get("slots"):
        return False
    verified = datetime.fromisoformat(receipt["verified_at"])
    now = datetime.fromisoformat(summary["at"])
    return NOON < verified <= now < min(CUTOFF, verified + timedelta(minutes=30))


def supervise(root):
    from scripts.lag_portable_control import once
    from maxrl.lag_ops_worker import utc, write_json

    with (root / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while True:
            try:
                if once(root) and not awaiting_late_plan(root):
                    return
            except Exception as exc:
                write_json(
                    root / "portable-summary.json",
                    dict(at=utc(), exceptions={"supervisor": str(exc)}),
                )
            time.sleep(600)


if __name__ == "__main__":
    supervise(Path(sys.argv[1]).resolve())
