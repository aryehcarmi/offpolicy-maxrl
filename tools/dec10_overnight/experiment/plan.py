"""Enumerate this night's exploratory configurations before data collection."""
import csv
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL = "added Dec 10, exploratory"
rows = []

def add(priority, task, seed, candidate_set, rule, rate, refresh, step, action, suffix="", condition=""):
    key = "-".join(str(x) for x in [priority, task, seed, candidate_set, rule, rate, refresh, action] if x != "")
    rows.append(dict(id=key + suffix, priority=priority, task=task, seed=seed, candidate_set=candidate_set,
                     rule=rule, rate=rate, refresh=refresh, step=step, action=action, condition=condition,
                     cohort=LABEL))

sort_seeds = range(201, 206)
cd_seeds = range(101, 106)
for rate, seed in itertools.product(["1e-5","1e-4"],sort_seeds):
    add(1,"sorting",seed,"fixed","SNIS",rate,0,64,"train")
for seed, shard in itertools.product(cd_seeds,range(4)):
    add(2,"countdown",seed,"B","sampler96","",0,f"{97+8*shard}-{104+8*shard}","generate",f"-s{shard}")
for arm, rates in [("Oracle-own",["1e-6","3e-6","1e-5","3e-5","1e-4"]),("Fresh",["3e-6","3e-5"])]:
    for rate in rates:
        add(3,"sorting",17,"tune",arm,rate,0,32,"train")
for arm,seed in itertools.product(["Oracle-own","Fresh"],sort_seeds):
    add(3,"sorting",seed,"fixed",arm,"selected",0,64,"train",condition="multiplier rate selected on seed 17; reuse existing same-rate Fresh where available")
for arm,rate,refresh in [("Oracle-own","1e-4",16),("C","1e-4",16),("SNIS","1e-4",16),("Oracle-own","1e-5",16),("Oracle-own","1e-4",8)]:
    for seed in sort_seeds:
        add(4,"sorting",seed,"periodic",arm,rate,refresh,64,"train",condition="if time remains" if refresh==8 else "")
add(5,"countdown",101,"A","Count","1e-6",0,32,"parity")
for bank in ["B","A"]:
    groups=[("Count","1e-6"),("Count","9e-6"),("Count","3e-6")] if bank=="B" else []
    groups += list(itertools.product(["SNIS","cap2"],["9e-6","3e-6"]))
    for (arm,rate), seed in itertools.product(groups,cd_seeds):
        add(5,"countdown",seed,bank,arm,rate,0,32,"train",condition="parity passed; B bank complete by 03:30 ET" if bank=="B" else "parity passed")
for bank,seed in itertools.product(["A","B"],cd_seeds):
    add(5,"countdown",seed,bank,"winner","selected",0,32,"test",condition="five-seed validation selection")
    add(5,"countdown",seed,bank,"winner","selected",0,32,"fresh-panel",condition="criterion met before launch cutoff")
for arm,seed in itertools.product(["C","Fresh"],cd_seeds):
    add(5,"countdown",seed,"control",arm,"frozen",0,32,"fresh-panel",condition="confirmation required; score shared control once")
parents=list(rows)
for p in parents:
    if p["task"]=="sorting" and p["step"]==64 and p["action"]=="train":
        add(p["priority"],"sorting",p["seed"],p["candidate_set"],p["rule"],p["rate"],p["refresh"],64,"confirm",condition="candidate for highlighting; run all six permutations and untouched 256 puzzles")
for arm,seed in itertools.product(["C","Fresh"],sort_seeds):
    add(4,"sorting",seed,"control",arm,"frozen",0,64,"confirm",condition="shared controls on untouched panel and permutations")
assert len(rows)==len({r["id"] for r in rows})
fields=list(rows[0])+["status","reason","workspace","attempt","handle","generated_responses","gpu_seconds","reserved_usd","estimated_usd","validation_pass1","validation_pass8","test_pass1","test_pass8"]
if __name__=="__main__":
    path=ROOT/"runs.csv"
    with path.open("x",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        writer.writerows(dict(r,status="planned") for r in rows)
    print(len(rows),"registered configurations, seed-level runs, confirmations and bank shards")

