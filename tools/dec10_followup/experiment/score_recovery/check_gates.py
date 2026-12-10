"""Exercise the real readout and scoring admission offline with synthetic outcomes."""
import csv
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import dispatch as scoring
import readout


def check(root):
    original=scoring.op.ROOT
    with (original/"runs.csv").open() as stream:
        reader=csv.DictReader(stream)
        rows=[r for r in reader if r["task"]=="countdown" and r["action"] in ("train","test","fresh-panel")]
        with (root/"runs.csv").open("w") as out:
            writer=csv.DictWriter(out,reader.fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    (root/"attempts").mkdir()
    repeats=set()
    for path in (original/"host/interrupted-call-evidence").glob("5-*-B-*-train-a1/diagnostic.json"):
        replica=root/path.relative_to(original)
        replica.parent.mkdir(parents=True)
        replica.write_text("{}")
        repeats.add(path.parent.name[:-3])
    assert len(repeats)==7
    attempts={}
    def record(row,attempt,state,result=None,**overrides):
        ident=row["id"]+f"-a{attempt}"
        req={**row,**overrides,"id":ident}
        data=dict(slot=row["id"],attempt=attempt,state=state,workspace=scoring.AFFINITY[row["seed"]],
                  request=req,record={"result":result or {}})
        attempts[ident]=data
        (root/"attempts"/(ident+".json")).write_text(json.dumps(data))
        return data
    def summarize():
        with patch.object(readout,"draw_plots"):
            readout.summarize(root,root/"report")
        return scoring.read(root/"report/decisions.json")
    parents={}
    # Make an originally unaffected slot retry successfully after its first infrastructure failure.
    retry_slot=next(r["id"] for r in scoring.TRAIN if r["candidate_set"]=="B" and r["seed"]==104)
    for row in scoring.TRAIN:
        bank=row["candidate_set"]
        a2=(bank=="A" and row["seed"] in (101,102)) or row["id"] in repeats or row["id"]==retry_slot
        if a2: record(row,1,"infrastructure_failure")
        rate=float(row["rate"])
        winner=row["rule"]=="cap2" and rate==9e-6
        result=dict(seed=row["seed"],candidate_set=bank,rule=row["rule"],rate=rate,
                    checkpoint_id="synthetic-"+row["id"],status="complete",panel="validation",
                    pass1=.51 if winner else .24,pass8=.65)
        a=record(row,2 if a2 else 1,"complete",result)
        if winner:parents[bank,row["seed"]]=a
    with patch.object(scoring.op,"ROOT",root):
        assert scoring.terminal_grid("A",attempts) and scoring.terminal_grid("B",attempts)
        for missing in [retry_slot+"-a2", next(iter(repeats))+"-a2"]:
            assert not scoring.terminal_grid("B",{k:v for k,v in attempts.items() if k!=missing})
        summarize()
        initial=scoring.eligible(attempts)
        assert len(initial)==10 and {r["action"] for r,q in initial}=={"test"}
        for row,q in initial:
            parent=parents[row["candidate_set"],row["seed"]]
            assert q["training_id"]==parent["request"]["id"]
            # Only A beats the frozen Count endpoints on the five held-out pairs.
            test=dict(panel="test",pass1=.85 if row["candidate_set"]=="A" else .08,pass8=.92,
                      checkpoint_id=q["checkpoint_id"])
            record(row,1,"complete",test,training_id=q["training_id"],rule=q["rule"],rate=q["rate"])
        decision=summarize()
        assert decision["countdown_confirm"]==["A"]
        assert decision["countdown_confirmation_details"][0]["candidate_set"]=="A"
        assert not decision["binding_issues"]
        fresh=[r for r,q in scoring.eligible(attempts) if r["action"]=="fresh-panel"]
        assert sum(r["candidate_set"]=="A" for r in fresh)==5
        assert sum(r["candidate_set"]=="control" for r in fresh)==10
        assert all(r["candidate_set"]!="B" for r in fresh)
        row,q=next((r,q) for r,q in initial if q["training_workspace"]=="aryehcarmi")
        with patch.object(scoring,"budget",return_value=scoring.RESERVATION+1.05):
            assert scoring.score_allocation(row,dict(q),{})["workspace"]=="acarmi"
            hold={r["id"]+"-a1":{"slot":r["id"]} for r in scoring.training_rows("B")}
            assert scoring.score_allocation(row,dict(q),hold)["workspace"]=="aryehcarmi"


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
    print("Passed: real decisions schema; retry gate; ten held-out slots; five qualifying A confirmations and ten controls; seed-104 budget.")
