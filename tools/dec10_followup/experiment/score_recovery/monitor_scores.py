"""Complete only the validation-selected Countdown comparisons, then close this extension."""
import collections
import datetime as dt
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from dispatch import SCORE_ROWS, RESERVATION, binding, eligible, result_finished, score_allocation, terminal_grid
from monitor_training import CODE, REPORT_PY, STATE, billing, call, op, read, stamp

HERE = Path(__file__).resolve().parent
EXT_STARTED = dt.datetime.fromisoformat("2026-12-10T05:35:00-05:00").timestamp()


def rebuild():
    call([REPORT_PY, str(CODE/"readout.py")], timeout=240)


def required_slots(attempts):
    return [r for r,q in eligible(attempts) if not result_finished(r,attempts)]


def write_results(attempts, decisions, remaining):
    configs = read(op.ROOT/"report/configurations.json")
    statuses = collections.Counter(a["state"] for a in attempts.values() if a["submitted"] >= EXT_STARTED)
    body = ["# Countdown recovery results", "",
            "This exploratory extension used the original seed sets and score-selection rules. "
            "The training and scoring deadlines were relaxed after the initial sweep.", ""]
    for bank in ("A","B"):
        selected = binding(bank,attempts,decisions)
        body += [f"## Set {bank}", ""]
        if not selected:
            body += ["No unique eligible five-seed validation winner.", ""]
            continue
        row = next(r for r in configs if (r["task"],r["candidate_set"],r["arm"],r["rate"]) ==
                    ("countdown",bank,selected["rule"],selected["rate"]))
        body += [f"The validation winner was {selected['rule']} at {selected['rate']:g}.", "",
                 "| Seed | Validation pass@1 | Test pass@1 | Test pass@8 |","|---:|---:|---:|---:|"]
        def fmt(n):
            return "—" if n is None else f"{n * 100:.2f}%"
        for seed in range(101,106):
            val = row["validation"]["per_seed"].get(str(seed),{})
            test = row["test"]["per_seed"].get(str(seed),{})
            body.append(f"| {seed} | {fmt(val.get('pass1'))} | {fmt(test.get('pass1'))} | {fmt(test.get('pass8'))} |")
        body.append("")
        for control in ("Count","Fresh"):
            comp = row["comparisons"][f"test_pass1_{control}"]
            if comp["n"]==5:
                body.append(f"Held-out pass@1 versus {control} was {comp['mean']:+.2f} points "
                            f"(95% paired interval {comp['lo']:+.2f} to {comp['hi']:+.2f}).")
        body.append("")
        checks=row.get("confirmation_checks",{})
        for name,comp in checks.items():
            if isinstance(comp,dict) and comp.get("n")==5:
                body += [f"{name.replace('_',' ')} was {comp['mean']:+.2f} points "
                         f"(95% paired interval {comp['lo']:+.2f} to {comp['hi']:+.2f}).", ""]
    body += ["## Coverage and cost", "", ", ".join(f"{n} {s}" for s,n in sorted(statuses.items()))+" extension attempts.", ""]
    costs = read(op.ROOT/"report/costs.json")
    for ws,c in costs.items():
        body.append(f"- {ws} used an estimated ${c['terminal_estimated_usd']:.2f} of its ${c['cap']:.0f} cap across the entire sweep.")
    if remaining:
        body += ["", f"{len(remaining)} eligible scores could not be admitted within the workspace budgets."]
    body += ["", "[All exploratory comparisons](../report/report.md) · [Run ledger](../runs.csv)", ""]
    (STATE/"results.md").write_text("\n".join(body))


def cycle(old_signature, last_billing):
    attempts = op.journal()
    training = read(STATE/"training-status.json",{})
    closed = training.get("state") in ("training terminal","seed 104 generation failed")
    # The training monitor polls both workspaces until all training is terminal.
    if closed:
        op.poll()
        attempts=op.journal()
        if time.monotonic()-last_billing>1700:
            for ws in op.CAP:
                call([op.PYTHON,str(CODE/"replay_recovery/monitor_training.py"),"billing",ws], ws)
            last_billing=time.monotonic()
    signature=tuple(sorted((a["request"]["id"],a["state"]) for a in attempts.values()
                           if a["request"]["task"]=="countdown"))
    if old_signature!=signature:
        rebuild()
    selection=eligible(attempts)
    for ws in op.CAP:
        if any((a:=score_allocation(row,dict(req),attempts)) and a["workspace"]==ws for row,req in selection):
            call([op.PYTHON,str(HERE/"dispatch.py"),"submit","--workspace",ws,"--limit","5"],ws,timeout=5400)
            attempts=op.journal()
    pending=required_slots(attempts)
    active=any(a["state"] in op.ACTIVE for a in attempts.values())
    status={"updated":stamp(),"training_state":training.get("state","in progress"),
            "test_slots":{a["slot"]:a["state"] for a in attempts.values()
                          if a["request"]["task"]=="countdown" and a["request"]["action"] in ("test","fresh-panel")},
            "eligible_scores_outstanding":len(pending)}
    grids_done=all(terminal_grid(b,attempts) for b in ("A","B"))
    if closed and not active and (grids_done or training.get("state")=="seed 104 generation failed"):
        available=any(score_allocation(row,dict(req),attempts) for row,req in eligible(attempts)
                      if not result_finished(row,attempts))
        if not pending or not available:
            op.export()
            rebuild()
            write_results(attempts,read(op.ROOT/"report/decisions.json"),pending)
            status["state"]="complete" if not pending else "budget reached"
    op.atomic(STATE/"scoring-status.json",status)
    if old_signature!=signature or status.get("state"):
        print(json.dumps(status),flush=True)
    return signature,last_billing,status.get("state")


def main():
    previous=None
    last_billing=float("-inf")
    with (STATE/".score-monitor.lock").open("a+") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while True:
            try:
                previous,last_billing,done=cycle(previous,last_billing)
                if done:
                    call([op.PYTHON,str(CODE/"replay/collect.py")],timeout=2400)
                    return
            except Exception as exc:
                print(stamp(),type(exc).__name__,str(exc),flush=True)
            time.sleep(180)


if __name__=="__main__":
    main()
