"""Replay archived Modal responses without accessing a workspace or running a worker."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import recovery_duplicate as duplicate


def load(path):
    return json.loads(path.read_bytes())


def check():
    root=duplicate.ROOT
    sample=root/"host/interrupted-call-evidence/5-countdown-102-B-Count-1e-6-0-train-a1"
    original=load(sample/"original-attempt.json")
    provider=load(sample/"provider.json")
    worker=load(sample/"worker.json")
    raw=load(sample/"raw-result.json")
    log=(sample/"worker.log").read_text()
    incomplete=duplicate.classify(original,provider,worker,raw,{},log,{"completed_puzzles":120},0)
    assert incomplete["status"]=="infrastructure_failure"
    assert incomplete["gpu_seconds"]==load(sample/"diagnostic.json")["gpu_seconds"]
    assert incomplete["result"]["completed_puzzles_reported"]==120
    assert not {"pass1","pass8"} & incomplete["result"].keys()
    active={**provider,"graph":[dict(provider["graph"][0],status="PENDING")]}
    assert duplicate.classify(original,active,worker,raw,{},log,{},0) is None
    early={k:v for k,v in worker.items() if k not in ("finished","gpu_seconds")}
    assert duplicate.classify(original,provider,early,raw,{},"",{},original["submitted"]) is None
    independent=next((root/"collected").glob("*/runs/5-countdown-*-train-*/validation/000032.json"))
    result=load(independent.parents[1]/"result.json")
    another=load(root/"attempts"/(result["id"]+".json"))
    graph={"graph":[{"status":"SUCCESS","handle":another["handle"]}]}
    endpoint=load(independent)
    complete=duplicate.classify(another,graph,{},result,endpoint,"",{},0)
    assert complete["status"]=="complete" and complete["result"]==result
    corrupted={**endpoint,"rows":endpoint["rows"][:-1]}
    assert duplicate.classify(another,graph,{},result,corrupted,"",{},0)["status"]=="failed"

    job=original["request"]["id"]
    handle=original["handle"]
    class Volume:
        def read_file(self,key):
            inputs={f"receipts/{job}/worker.json":"worker.json", f"receipts/{job}/worker.log":"worker.log",
                    f"runs/{job}/result.json":"raw-result.json"}
            if key not in inputs:raise FileNotFoundError(key)
            return [(sample/inputs[key]).read_bytes()]
    parts=[SimpleNamespace(function_call_id=handle,input_id="input",task_id="",status=SimpleNamespace(name="SUCCESS"))]
    call=SimpleNamespace(get_call_graph=lambda:parts)
    with tempfile.TemporaryDirectory() as tmp, patch.object(duplicate,"ROOT",Path(tmp)):
        folder=Path(tmp)
        (folder/"attempts").mkdir()
        (folder/"code").mkdir()
        (folder/"code/replay").symlink_to(root/"code/replay",target_is_directory=True)
        attempt_path=folder/"attempts"/(job+".json")
        attempt_path.write_bytes((sample/"original-attempt.json").read_bytes())
        def resolve():
            return duplicate.resolve(job,handle,provider["returned"],call,Volume(),(FileNotFoundError,),original["workspace"])
        assert resolve()=={"finished":True,"record":provider["returned"]}  # old jobs are outside the scope
        attempt_path.write_bytes(duplicate.document(dict(original,recovery_scope="authorized Countdown extension")))
        before=attempt_path.read_bytes()
        fixed=resolve()
        assert fixed==resolve() and fixed["finished"] and fixed["record"]["status"]=="infrastructure_failure"
        evidence=folder/fixed["record"]["evidence"]
        assert (evidence.parent/"original-attempt.json").read_bytes()==before==attempt_path.read_bytes()
        for name in ("worker.json","raw-result.json","worker.log"):
            assert (evidence.parent/name).read_bytes()==(sample/name).read_bytes()


if __name__=="__main__":
    check()
    print("Passed: archived self-duplicate with 120/128 puzzles, provider/worker still active, valid/corrupt complete endpoint, immutable evidence, original scope.")
