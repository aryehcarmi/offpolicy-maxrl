"""Register the one-night controller and watchdog in the current Mac GUI session."""
import argparse
import os
import plistlib
import subprocess
import sys
from pathlib import Path
from service import HERE, ROOT, LOG, LABEL


def register(mode):
    name=LABEL+"."+mode
    domain="gui/"+str(os.getuid())
    plist=LOG/(name+".plist")
    LOG.mkdir(parents=True,exist_ok=True)
    config={
        "Label":name, "ProgramArguments":["/usr/bin/caffeinate","-i","-s",sys.executable,
                                          "-u",str(HERE/"service.py"),mode],
        "RunAtLoad":True,"KeepAlive":{"SuccessfulExit":False},"ThrottleInterval":20,
        "WorkingDirectory":str(ROOT),"ProcessType":"Background","Umask":0o077,
        "StandardOutPath":str(LOG/(mode+".log")),"StandardErrorPath":str(LOG/(mode+".log")),
        "EnvironmentVariables":{"PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1",
               "PATH":str(Path.home()/".local/bin")+":/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"}
    }
    expected=plistlib.dumps(config)
    if plist.is_file() and plist.read_bytes()!=expected:
        raise RuntimeError("Existing service definition differs")
    exists=subprocess.run(["/bin/launchctl","print",domain+"/"+name],capture_output=True,text=True)
    if exists.returncode==0:
        if str(plist) not in exists.stdout:
            raise RuntimeError("An unrelated job already owns this label")
        print("Already registered",name,flush=True)
        return
    with plist.open("wb") as f:
        f.write(expected)
    os.chmod(plist,0o600)
    subprocess.run(["/usr/bin/plutil","-lint",str(plist)],check=True)
    subprocess.run(["/bin/launchctl","bootstrap",domain,str(plist)],check=True)
    print("Registered",domain+"/"+name,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("watchdog","controller"))
    mode=parser.parse_args().mode
    if mode=="controller" and not (ROOT/"code/controller.py").is_file():
        raise SystemExit("Controller source is not ready")
    register(mode)
