"""Finish Countdown recovery training, refresh expenses, and rebuild the local readout."""
import collections
import datetime as dt
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from dispatch_countdown import BY_BANK, CODE, RESERVATION, budget, training_rows
import operations as op

HERE = Path(__file__).resolve().parent
ROOT = op.ROOT
STATE = ROOT / "extension"
REPORT_PY = str(ROOT.parents[2] / "offpolicy-maxrl/.venv/bin/python")
POLL_SECONDS = 120


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def call(command, workspace=None, timeout=150):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MODAL_ENVIRONMENT": "main"}
    if workspace:
        env["MODAL_PROFILE"] = op.PROFILE[workspace]
    subprocess.run(command, env=env, timeout=timeout, check=True)


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def billing(workspace):
    import modal
    sys.path.insert(0, str(CODE / "replay"))
    from collect import billing as snapshot
    ws = modal.Workspace.from_context().hydrate()
    if ws.name != workspace:
        raise ValueError("Workspace mismatch")
    snapshot(ws, workspace)


def iterate(last_billing, previous):
    op.poll()
    if time.monotonic() - last_billing > 1700:
        for workspace in op.CAP:
            call([op.PYTHON, __file__, "billing", workspace], workspace)
        last_billing = time.monotonic()
    attempts = op.journal()
    bank = read(ROOT / "banks/B/104/collection.json", {})
    verified_bank = bool(bank.get("verified") and bank.get("downloaded_steps") == 32)
    slots = training_rows("B")
    b_pending = [r for r in slots if r["id"]+"-a1" not in attempts]
    if verified_bank and b_pending and budget("aryehcarmi", attempts) >= RESERVATION + 1:
        call([op.PYTHON, str(HERE / "dispatch_countdown.py"), "submit", "B"], "aryehcarmi")
        attempts = op.journal()
        b_pending = [r for r in slots if r["id"]+"-a1" not in attempts]
    training = [a for a in attempts.values() if a["request"]["task"]=="countdown"
                and a["request"]["action"]=="train" and (a["attempt"]==2 or
                (a["request"]["seed"]==104 and a["request"]["candidate_set"]=="B"))]
    tally = dict(collections.Counter(a["state"] for a in training))
    running = any(a["state"] in op.ACTIVE for a in training)
    status = {"updated": stamp(), "seed_104_bank_verified": verified_bank,
              "training_and_resumed_validations": tally, "seed_104_calls_waiting": len(b_pending),
              "headroom_after_commitments_usd": {ws:round(budget(ws, attempts), 2) for ws in op.CAP}}
    if not running and verified_bank:
        if not b_pending:
            status["state"] = "training terminal"
        elif budget("aryehcarmi", attempts) < RESERVATION + 1:
            status["state"] = "training waiting for workspace headroom"
    if not verified_bank and not running and (STATE / "extension-b104-shard0-a2/provider-result.json").is_file():
        provider = read(STATE / "extension-b104-shard0-a2/provider-result.json", {})
        if provider.get("status") in ("failed","timeout","numerical_failure","infrastructure_failure"):
            status["state"] = "seed 104 generation failed"
    signature = (verified_bank, len(b_pending), tuple(sorted(tally.items())))
    if signature != previous:
        call([REPORT_PY, str(CODE/"readout.py")], timeout=180)
        print(json.dumps(status), flush=True)
    op.atomic(STATE / "training-status.json",status)
    return last_billing, signature, status.get("state","")


def main():
    previous = None
    last_billing = float("-inf")
    with (STATE/".training-monitor.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while True:
            try:
                last_billing, previous, state = iterate(last_billing, previous)
                if state in ("training terminal","seed 104 generation failed"):
                    return
            except Exception as exc:
                print(stamp(), type(exc).__name__, str(exc), flush=True)
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="billing" and sys.argv[2] in op.CAP:
        billing(sys.argv[2])
    elif len(sys.argv)==1:
        main()
    else:
        raise SystemExit("Expected no arguments or billing WORKSPACE")
