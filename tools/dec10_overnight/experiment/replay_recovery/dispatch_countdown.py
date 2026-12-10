"""Submit the specifically registered Countdown training recoveries. One reservation per call."""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import operations as op

APP = "maxrl-dec10-exploratory-replay-recovery"
BY_BANK = {"A": "acarmi", "B": "aryehcarmi"}
SECONDS = 3900
RESERVATION = (SECONDS + 300) * op.RESERVE_RATE / 3600
BANK_SLOT = "2-countdown-104-B-sampler96-0-generate-s0"
PARITY = "5-countdown-101-A-Count-1e-6-0-parity-a1"


def budget(workspace, attempts):
    records = [a for a in attempts.values() if a["workspace"] == workspace]
    terminal = [a for a in records if a["state"] not in op.ACTIVE]
    spent = sum(a.get("estimated_usd", 0) for a in terminal)
    bill = op.ROOT / "collected" / workspace / "billing/latest.json"
    if bill.exists():
        latest = json.loads(bill.read_bytes())
        through = datetime.fromisoformat(latest["full_interval_end"]).timestamp()
        newer = sum(a.get("estimated_usd", 0) for a in terminal if a.get("finished", time.time()) > through)
        spent = max(spent, float(latest["tagged_reported_usd"]) + newer)
    reserved = sum(a["reserved_usd"] for a in records if a["state"] in op.ACTIVE)
    if workspace == "aryehcarmi" and BANK_SLOT + "-a2" not in attempts:
        reserved += 1.74
    return op.CAP[workspace] - spent - reserved


def inputs(bank, attempts):
    parity = attempts[PARITY]["record"]["result"]
    if parity["status"] != "complete" or len(parity["parity_checks"]) != 2:
        raise ValueError("Original replay parity check is missing")
    if bank == "A":
        verification = json.loads((op.ROOT / "collected/acarmi/recovery-a-banks.json").read_bytes())
        for seed in ("101", "102"):
            if verification["inputs"][seed]["file_pairs_listed"] != 32:
                raise ValueError("Missing original bank")
    else:
        collection = json.loads((op.ROOT / "banks/B/104/collection.json").read_bytes())
        if not collection["verified"] or collection["downloaded_steps"] != 32:
            raise ValueError("Awaiting the verified complete seed-104 bank")
    return parity


def training_rows(bank):
    seeds = {101, 102} if bank == "A" else {104}
    rows = [row for row in op.rows if row["task"] == "countdown" and row["action"] == "train"
            and row["candidate_set"] == bank and row["seed"] in seeds]
    if len(rows) != {"A": 8, "B": 7}[bank]:
        raise ValueError("Unexpected recovery set")
    return rows


def submit(bank):
    import modal
    workspace = BY_BANK[bank]
    if os.environ.get("MODAL_PROFILE") != op.PROFILE[workspace] or modal.Workspace.from_context().hydrate().name != workspace:
        raise ValueError("Workspace binding differs")
    worker = modal.Function.from_name(APP, "run", environment_name="main").hydrate()
    rows = training_rows(bank)
    with op.guard():
        attempts = op.journal()
        parity = inputs(bank, attempts)
        for row in rows:
            original = attempts.get(row["id"] + "-a1")
            if bank == "A":
                if not original or original["state"] != "failed" or "FileNotFoundError" not in original["reason"]:
                    raise ValueError("Only failed input lookups may be retried")
        for row in rows:
            ident = row["id"] + ("-a2" if bank == "A" else "-a1")
            if ident in attempts:
                continue
            if budget(workspace, attempts) < RESERVATION + 1:
                print("Waiting for budget", workspace, row["id"], flush=True)
                break
            req = dict(row, id=ident, kind="replay", arm=row["rule"], rate=float(row["rate"]),
                       parity_receipt=parity, seconds=SECONDS)
            a = dict(slot=row["id"], request=req, workspace=workspace, attempt=2 if bank=="A" else 1,
                     state="reserved", submitted=time.time(), reserved_usd=RESERVATION, estimated_usd=0,
                     recovery_scope="authorized Countdown extension")
            op.atomic(op.ATT / (ident + ".json"), a)
            attempts[ident] = a
    op.export()
    for row in rows:
        ident = row["id"] + ("-a2" if bank == "A" else "-a1")
        path = op.ATT / (ident + ".json")
        with op.guard():
            if not path.exists():
                continue
            a = json.loads(path.read_bytes())
            if a["state"] != "reserved":
                continue
            a.update(state="submission_uncertain", submit_started=time.time())
            op.atomic(path, a)
            try:
                call = worker.spawn(a["request"])
                a.update(state="submitted", handle=call.object_id)
            except Exception as exc:
                a["reason"] = str(exc)
                raise
            finally:
                op.atomic(path, a)
            print(ident, a["state"], a.get("handle", ""), flush=True)
    op.export()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "submit"))
    parser.add_argument("bank", choices=BY_BANK)
    args = parser.parse_args()
    if args.action == "inspect":
        attempts = op.journal()
        print(len(training_rows(args.bank)), "specific training slots", "headroom before new reservations",
              round(budget(BY_BANK[args.bank], attempts), 2))
        if args.bank == "A":
            inputs(args.bank, attempts)
    else:
        submit(args.bank)
