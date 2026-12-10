"""Request a safe cycle-boundary reload and wait for the new controller's first completed cycle."""
import datetime as dt
import fcntl
import json
import os
import signal
import subprocess
import time
from service import ROOT,LOG,LABEL,record


def read(path):
    return json.loads(path.read_bytes())


def main():
    heart=ROOT/"supervisor-status.json"
    if time.time()>=dt.datetime.fromisoformat("2026-12-10T06:58:00-05:00").timestamp():
        raise RuntimeError("Deadline processing is already underway")
    previous=read(heart)
    old=previous["pid"]
    version=LOG/"controller-version.json"
    if version.is_file() and read(version)["pid"]==old:
        record("reload-request.json",dict(pid=old,requested_at=dt.datetime.now(dt.timezone.utc).isoformat()))
    else:
        # One-time transition for the original worker launched without a boundary hook.
        # A just-completed heartbeat precedes its 105-second idle sleep. Hold the dispatcher
        # lock and verify its exact parent and command to avoid interrupting a submission.
        end=time.monotonic()+230
        while time.monotonic()<end:
            h=read(heart)
            age=time.time()-dt.datetime.fromisoformat(h["updated"]).timestamp()
            if h["pid"]!=old:
                raise RuntimeError("Controller changed while requesting initial reload")
            if 1<age<95:
                with (ROOT/".dispatcher.lock").open("a+") as lock:
                    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        time.sleep(1)
                        continue
                    parent=read(LOG/"controller-process.json")["pid"]
                    command=subprocess.check_output(["/bin/ps","-p",str(old),"-o","ppid=,command="],text=True).strip()
                    ppid,command=command.split(maxsplit=1)
                    if int(ppid)!=parent or not command.endswith(" -u "+str(ROOT/"code/controller.py")):
                        raise ValueError("Controller PID or parent does not match the registered process")
                    os.kill(old,signal.SIGTERM)
                    break
            time.sleep(1)
        else: raise TimeoutError("No safe-between-cycles reload window")
    end=time.monotonic()+300
    while time.monotonic()<end:
        if version.exists():
            v=read(version); h=read(heart)
            if v["pid"]!=old and h.get("pid")==v["pid"] and "active" in h:
                print(json.dumps(dict(old=old,new=h,source=v["sha256"]),sort_keys=True),flush=True)
                return
        time.sleep(1)
    raise TimeoutError("New supervisor version has not yet completed a scheduling cycle")


if __name__=="__main__":
    main()
