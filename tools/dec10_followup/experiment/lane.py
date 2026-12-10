"""Narrow Modal transport for the registered Dec 10 sweep."""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import modal

PROFILE=os.environ["MODAL_PROFILE"]
if PROFILE not in {"acarmi","profile-secondary"}:
    raise SystemExit("unsupported workspace")
command=sys.argv[1]
data=json.load(sys.stdin)
if command=="spawn":
    if datetime.now().timestamp()>=datetime.fromisoformat("2026-12-10T04:30:00-05:00").timestamp():
        raise SystemExit("launch cutoff")
    kind=data["kind"]
    target="sort-confirm" if kind=="sorting" and data.get("action")=="confirm" else kind
    fn=modal.Function.from_name("maxrl-dec10-exploratory-"+target,"run",environment_name="main")
    handle=fn.with_options(timeout=data["seconds"]+75).spawn(data)
    print(json.dumps({"handle":handle.object_id}))
elif command=="recover":
    claims=modal.Dict.from_name("dec10-overnight-exploratory-claims",environment_name="main")
    print(json.dumps({job:claim[1] for job in data if (claim:=claims.get(job)) and claim[0]==job}))
elif command=="read":
    volume=modal.Volume.from_name("dec10-overnight-exploratory-v1",environment_name="main")
    print(b"".join(volume.read_file(data["path"])).decode())
elif command=="poll":
    def result(rec):
        job,handle=rec
        call=modal.FunctionCall.from_id(handle)
        try:
            r=call.get(timeout=0)
            if isinstance(r,dict) and r.get("status")=="duplicate" and r.get("original_handle")==handle:
                from host.recovery_duplicate import resolve
                volume=modal.Volume.from_name("dec10-overnight-exploratory-v1",environment_name="main")
                try:
                    return job,resolve(job,handle,r,call,volume,(FileNotFoundError,modal.exception.NotFoundError),
                                       "acarmi" if PROFILE=="acarmi" else "aryehcarmi")
                except Exception as exc:
                    # A failed evidence read is transient and cannot prove a terminal outcome.
                    return job,{"finished":False,"poll_error":"Self-referential result check: "+repr(exc)}
            return job,{"finished":True,"record":r}
        except TimeoutError as exc:
            if isinstance(exc,modal.exception.FunctionTimeoutError):
                return job,{"finished":True,"record":{"status":"timeout","reason":str(exc)}}
            return job,{"finished":False}
        except (modal.exception.ExecutionError,modal.exception.RemoteError) as exc:
            return job,{"finished":True,"record":{"status":"provider_failure","reason":str(exc)}}
        except Exception as exc:
            try:
                parts=call.get_call_graph()
                state=next((p.status.name for p in parts if p.function_call_id==handle),None)
                if state in ("TERMINATED","TIMEOUT","FAILURE","INIT_FAILURE"):
                    return job,{"finished":True,"record":{"status":"timeout" if state=="TIMEOUT" else "provider_failure","reason":state+": "+str(exc)}}
            except Exception:
                pass
            return job,{"finished":False,"poll_error":type(exc).__name__+": "+str(exc)}
    with ThreadPoolExecutor(max_workers=8) as pool:
        print(json.dumps(dict(pool.map(result,data.items()))))
elif command=="cancel":
    for handle in data.values():
        modal.FunctionCall.from_id(handle).cancel(terminate_containers=True)
    print("{}")
else:
    raise SystemExit(command)

