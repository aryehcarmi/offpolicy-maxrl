"""At the Dec 10 deadline, cancel only calls belonging to verified overnight journal entries."""
import concurrent.futures
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
LOG = ROOT / "host"
sys.path.insert(0, str(CODE))
import operations as ops
from plan import LABEL, rows

TARGET = dt.datetime.fromisoformat("2026-12-10T06:58:00-05:00").timestamp()
ALLOWED = {r["id"] for r in rows}


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save(name, obj):
    LOG.mkdir(parents=True, exist_ok=True)
    destination = LOG / name
    tmp = destination.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")
    tmp.replace(destination)


def journal_handles():
    active = {}
    uncertain = {}
    errors = {}
    for file in sorted(ops.ATT.glob("*.json")):
        try:
            record = json.loads(file.read_bytes())
            if record["state"] not in ops.ACTIVE:
                continue
            req = record["request"]
            job = file.stem
            if (req.get("id") != job or req.get("cohort") != LABEL or
                    record.get("workspace") not in ops.CAP or record.get("slot") not in ALLOWED or
                    record.get("attempt") not in (1, 2) or job != f"{record['slot']}-a{record['attempt']}"):
                raise ValueError("Active request identity does not match this sweep")
            handle = record.get("handle")
            if handle is None:
                uncertain[job] = record["workspace"]
            elif isinstance(handle, str) and re.fullmatch(r"fc-[A-Za-z0-9]+",handle):
                active[job] = [record["workspace"], handle]
            else:
                raise ValueError("Unexpected FunctionCall handle")
        except (ValueError, KeyError) as exc:
            errors[file.stem] = str(exc)
    return active, uncertain, errors


def remote(command, targets):
    """One isolated RPC per handle, so one stale handle cannot hide remaining jobs."""
    results = {}
    def rpc(job, pair):
        workspace, handle = pair
        if command == "read":
            return ops.transport(workspace, "read", {"path":f"receipts/{job}/worker.json"})
        response = ops.transport(workspace, command, {job:handle})
        return response.get(job,{}) if command=="poll" else response
    if targets:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(24,len(targets))) as pool:
            futures = {pool.submit(rpc,k,v):k for k,v in targets.items()}
            for future in concurrent.futures.as_completed(futures):
                k = futures[future]
                try:
                    results[k] = {"ok":True,"reply":future.result()}
                except Exception as exc:
                    results[k] = {"ok":False,"error":str(exc)[-1200:]}
    return results


def wait_until(target):
    while time.time()<target:
        time.sleep(min(45, max(0.05, target-time.time())))


def main():
    save("watchdog-started.json", dict(pid=os.getpid(), target="2026-12-10T06:58:00-05:00",
                                      started_at=stamp()))
    # Pre-fetch completion statuses before the cutoff, leaving the full final two minutes for cancellation.
    wait_until(TARGET-90)
    active, uncertain, errors = journal_handles()
    if uncertain:
        looked_up = remote("read", {job:(ws,None) for job,ws in uncertain.items()})
        for job, res in looked_up.items():
            receipt = res.get("reply",{})
            if (res["ok"] and receipt.get("id")==job and isinstance(receipt.get("handle"), str)
                    and re.fullmatch(r"fc-[A-Za-z0-9]+", receipt["handle"])):
                active[job] = [uncertain[job],receipt["handle"]]
    else:
        looked_up = {}
    prior = remote("poll", active)
    save("watchdog-precheck.json", dict(at=stamp(), handles=active, uncertain=uncertain,
                                       identity_errors=errors, receipts=looked_up, poll=prior))
    wait_until(TARGET)
    # Refresh the journal; completions persist, and no new launches have been allowed for over two hours.
    current, unknown, errors2 = journal_handles()
    for job, ws in unknown.items():
        if job in active and active[job][0]==ws:
            current[job]=active[job]
    candidates = {k:v for k,v in current.items() if not (
        active.get(k)==v and prior.get(k,{}).get("reply",{}).get("finished") is True)}
    audit = dict(at=stamp(), target="2026-12-10T06:58:00-05:00", candidates=candidates,
                 unknown_handles={k:w for k,w in unknown.items() if k not in current}, identity_errors=errors2)
    save("watchdog-cancellations.json",audit)
    # Freeze and identify the complete candidate set before transmitting a cancellation.
    audit["calls"] = remote("cancel",candidates)
    failed = {k:candidates[k] for k,result in audit["calls"].items() if not result["ok"]}
    if failed and time.time() < TARGET+90:
        audit["retry"] = remote("cancel",failed)
    audit["completed_at"] = stamp()
    save("watchdog-cancellations.json",audit)
    print(json.dumps(dict(candidates=len(candidates),unknown=len(audit["unknown_handles"]),
                          completed_at=audit["completed_at"])),flush=True)


if __name__ == "__main__":
    main()
