"""Run the current controller and acknowledge explicit reloads only at cycle boundaries."""
import hashlib
import json
import os
import sys
from pathlib import Path
from service import ROOT, LOG, record, stamp

CODE=ROOT/"code"
sys.path.insert(0,str(CODE))
import controller

class ReloadAtBoundary(BaseException):
    pass


def main():
    cycle=controller.cycle
    request=LOG/"reload-request.json"
    def requested():
        return request.is_file() and json.loads(request.read_bytes()).get("pid")==os.getpid()
    def checked_cycle():
        if requested():
            raise ReloadAtBoundary
        result=cycle()
        if requested():
            raise ReloadAtBoundary
        return result
    controller.cycle=checked_cycle
    relevant=("controller.py","operations.py","plan.py","start_banks.py")
    record("controller-version.json",dict(pid=os.getpid(),loaded_at=stamp(),
           sha256={f:hashlib.sha256((CODE/f).read_bytes()).hexdigest() for f in relevant}))
    try:
        controller.main()
    except ReloadAtBoundary:
        print(f"{stamp()} controller completed cycle-boundary reload",flush=True)
        return 75
    return 0


if __name__=="__main__":
    raise SystemExit(main())
