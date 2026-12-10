"""Own a single overnight launchd service and release both registrations when work ends."""
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
LOG=ROOT/"host"
LABEL="org.maxrl.dec10-overnight-exploratory"
DEADLINE=dt.datetime.fromisoformat("2026-12-10T07:00:00-05:00").timestamp()


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def record(name, obj):
    tmp=LOG/(name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")
    tmp.replace(LOG/name)


def unregister(mode):
    other="watchdog" if mode=="controller" else "controller"
    if not (LOG/f"{other}-exit.json").is_file():
        return
    # Neither plist is in a LaunchAgents folder. Removing the two active registrations
    # here releases the single night's sleep assertions and prevents future invocations.
    record("retirement.json",dict(at=stamp(),services=[LABEL+"."+other,LABEL+"."+mode]))
    for which in (other,mode):
        subprocess.run(["/bin/launchctl","bootout",f"gui/{os.getuid()}/{LABEL}.{which}"],
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def main(mode):
    if mode not in ("controller","watchdog"):
        raise ValueError("Unknown overnight process")
    LOG.mkdir(parents=True,exist_ok=True)
    if (LOG/f"{mode}-exit.json").exists():
        unregister(mode)
        return 0
    started=stamp()
    target=HERE/"controller_entry.py" if mode=="controller" else HERE/"watchdog.py"
    record(f"{mode}-process.json",dict(at=started,pid=os.getpid(),script=str(target.name)))
    print(f"{started} starting {mode}",flush=True)
    while True:
        result=subprocess.run([sys.executable,"-u",str(target)],cwd=ROOT,check=False)
        rc=result.returncode
        if mode=="controller" and rc==75 and time.time()<DEADLINE:
            continue
        break
    if rc!=0 and time.time()<DEADLINE+120:
        # launchd retries with a short throttle only on unexpected process termination.
        print(f"{stamp()} {mode} exited {rc}; launchd will relaunch",flush=True)
        return rc if rc>0 else 1
    record(f"{mode}-exit.json",dict(started=started,finished=stamp(),code=rc))
    unregister(mode)
    return 0


if __name__=="__main__":
    raise SystemExit(main(sys.argv[1]))
