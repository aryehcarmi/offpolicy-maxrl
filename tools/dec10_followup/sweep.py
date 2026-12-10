"""Rebuild the exploratory readout and conditional ranking solely from saved receipts."""
import csv
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

LABEL = "added Dec 10, exploratory"
ACTIVE = {"reserved","submitted","submission_uncertain"}
PENDING = ACTIVE | {"","planned","queued","ready"}
SEEDS = {"sorting":set(range(201,206)), "countdown":set(range(101,106))}
T = {2:12.7062047364,3:4.3026527297,4:3.1824463053,5:2.7764451052}
GRID = (1e-6,3e-6,1e-5,3e-5,1e-4)
METRICS=("pass1","pass8")


def load(p):
    return json.loads(p.read_text())


def read_csv(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path, value):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
        f.write(value)
    Path(f.name).replace(path)


def rateval(r):
    try:
        return float(r)
    except (ValueError,TypeError):
        return None


def csv_out(path, rows, fields):
    import io
    text=io.StringIO()
    out=csv.DictWriter(text,fieldnames=[*fields, "cohort"],extrasaction="ignore",lineterminator="\n")
    out.writeheader()
    out.writerows({**row, "cohort": LABEL} for row in rows)
    save(path,text.getvalue())


def paired(x,y):
    keys=sorted(x.keys() & y.keys())
    d=[100*(x[i]-y[i]) for i in keys]
    if not d:
        return {"n":0,"seeds":[],"points":[],"mean":None,"lo":None,"hi":None}
    mean=fmean(d)
    width=T[len(d)]*stdev(d)/math.sqrt(len(d)) if len(d)>1 else None
    return dict(n=len(d),seeds=keys,points=d,mean=mean,lo=mean-width if width is not None else None,
                hi=mean+width if width is not None else None)


def display_ci(c):
    if not c["n"]:
        return "—"
    return f'{c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] (n={c["n"]})' if c["lo"] is not None else f'{c["mean"]:+.2f} (n=1)'


def score(raw,metric):
    return {s:v[metric] for s,v in raw.items() if isinstance(v,dict) and v.get(metric) is not None}


def aggregates(raw):
    return {m:100*fmean(score(raw,m).values()) if score(raw,m) else None for m in METRICS}


def references(frozen):
    ref={}
    for split in ("validation","test"):
        for row in read_csv(frozen/f"{split}-endpoints.csv"):
            ref[row["task"],row["arm"],int(row["seed"]),split]={m:float(row[split+"_"+m]) for m in METRICS}
    return ref


def baseline(ref,task,arm,panel):
    return {s:v for (t,a,s,p),v in ref.items() if (t,a,p)==(task,arm,panel)}


def group_key(row,req):
    return (int(row["priority"]),row["task"],row["candidate_set"],req.get("rule",row["rule"]),
            rateval(req.get("rate",row["rate"])),int(row["refresh"]))


def summarize(root, out, frozen):
    """Apply the follow-up experiments' original selection, comparison and confirmation rules."""
    planned=read_csv(root/"runs.csv")
    attempts=[load(p) for p in sorted((root/"attempts").glob("*.json"))]
    latest={a["slot"]:a for a in sorted(attempts,key=lambda a:int(a["attempt"]))}
    ref=references(frozen)
    groups=defaultdict(lambda:{"validation":{},"test":{},"rows":[],"parents":{},"confirmation":{},"planned":set()})
    confirm_controls={}
    candidate_bindings={}
    binding_issues=[]
    parent_checkpoints={}
    cd_confirm={}
    tuning_data=defaultdict(dict)
    for rate in (1e-6,1e-5,1e-4):
        d=root/"references/sorting-tuning"/f"sort-tune-Fresh-{rate:.0e}"
        if (d/"validation/000032.json").is_file():
            tuning_data["Fresh"][rate]=fmean(load(d/"validation"/f"{step:06}.json")["pass8"] for step in (16,24,32))
    for row in planned:
        ident=row["id"]
        a=latest.get(ident,{})
        req=a.get("request",row)
        seed=int(row["seed"])
        result=a.get("record",{}).get("result") or {}
        complete=a.get("state",row["status"])=="complete"
        if row["action"]=="train":
            k=group_key(row,req)
            group=groups[k]
            group["rows"].append(row)
            group["planned"].add(seed)
            if not complete:
                continue
            if row["task"]=="sorting":
                vs=result.get("validation") or {}
                ts=result.get("test") or {}
                if row["candidate_set"]=="tune" and "validation_by_update" in result:
                    tuning_data[k[3]][k[4]]=fmean(result["validation_by_update"][str(s)]["pass8"] for s in (16,24,32))
            else:
                vs=result if result.get("panel")=="validation" else {}
                ts={}
            if vs.get("pass1") is not None:
                group["validation"][seed]={m:vs[m] for m in METRICS}
            if ts.get("pass1") is not None:
                group["test"][seed]={m:ts[m] for m in METRICS}
            group["parents"][seed]={"attempt":req["id"],"workspace":a.get("workspace")}
            candidate_bindings[req["id"]]=(k,seed)
            parent_checkpoints[req["id"]]=result.get("checkpoint_id")
    # Conditional test and independent-panel slots contain the winning training arm in the bound request.
    for row in planned:
        a=latest.get(row["id"],{})
        if a.get("state")!="complete":
            continue
        req=a["request"]
        result=a.get("record",{}).get("result") or {}
        seed=int(row["seed"])
        action=row["action"]
        if row["task"]=="countdown" and action in ("test","fresh-panel"):
            train_id=req.get("train_id") or req.get("training_id") or req.get("parent_id") or req.get("parent")
            if isinstance(train_id,str): train_id=Path(train_id).name
            key=candidate_bindings.get(train_id)
            is_control=row["candidate_set"]=="control" and bool(req.get("baseline_arm"))
            if not is_control:
                expected=parent_checkpoints.get(train_id)
                if not key or key[1]!=seed or not expected or result.get("checkpoint_id")!=expected:
                    binding_issues.append({"slot":row["id"],"reason":"Countdown scoring receipt does not match its training checkpoint"})
                    continue
                k=key[0]
                if (k[2],k[3],k[4])!=(req["candidate_set"],req["rule"],rateval(req["rate"])):
                    binding_issues.append({"slot":row["id"],"reason":"Countdown scoring configuration differs from parent"})
                    continue
            if key and action=="test":
                groups[key[0]]["test"][seed]={m:result[m] for m in METRICS}
            if action=="fresh-panel":
                cd_confirm[req["candidate_set"],req["rule"],rateval(req["rate"]),seed]=result
        if row["task"]=="sorting" and action=="confirm" and result.get("untouched"):
            if req.get("baseline_replay"):
                if (result.get("frozen_panel_check") or {}).get("status")!="matched":
                    binding_issues.append({"slot":row["id"],"reason":"Baseline reconstruction has no passing check"})
                    continue
                if row["candidate_set"]=="control":
                    confirm_controls[row["rule"],seed]=result
                elif req["arm"]=="Fresh" and rateval(req.get("rate"))==1e-6 and seed in (201,202,203):
                    groups[(3,"sorting","fixed","Fresh",1e-6,0)]["confirmation"][seed]=result
                continue
            parent_id=Path(req.get("parent","")).name
            key=candidate_bindings.get(parent_id)
            expected=parent_checkpoints.get(parent_id)
            if not key or key[1]!=seed or not expected or result.get("checkpoint_id")!=expected:
                binding_issues.append({"slot":row["id"],"reason":"Sorting confirmation does not match its training checkpoint"})
                continue
            groups[key[0]]["confirmation"][seed]=result

    newfresh={}
    for k,g in groups.items():
        if k[1]=="sorting" and k[3]=="Fresh" and k[2]=="fixed" and not k[5] and k[4]:
            for panel in ("validation","test"):
                for s,v in g[panel].items(): newfresh[k[4],s,panel]=v
    def fresh(k,panel):
        _,task,_,_,rate,_=k
        if task=="countdown": return baseline(ref,task,"F32",panel)
        stored=baseline(ref,task,"Fresh",panel) if rate==1e-4 else (baseline(ref,task,"Fresh-1e-6",panel) if rate==1e-6 else {})
        return {**stored, **{s:v for (lr,s,p),v in newfresh.items() if lr==rate and p==panel}}

    tuning={}
    for arm in ("Fresh","Oracle-own"):
        curve=tuning_data[arm]
        best=min(GRID,key=lambda r:(-curve[r],r)) if all(r in curve for r in GRID) else None
        tuning[arm]=dict(rate=best,mean_validation_pass8_by_rate={f"{r:.0e}":v for r,v in sorted(curve.items())},
                         criterion="mean pass@8 at updates 16,24,32; ties use smaller rate")
    selected=tuning["Oracle-own"]["rate"]
    if selected is not None:
        # Keep reused seed-level endpoints in their assigned own-rate Fresh comparison.
        # Reuse came from the three published seeds at 1e-6 or the five at 1e-4.
        for row in planned:
            if row["task"]!="sorting" or row["action"]!="train" or row["rule"]!="Fresh" or row["candidate_set"]!="fixed":
                continue
            seeded=int(row["seed"])
            original_arm="Fresh" if selected==1e-4 else ("Fresh-1e-6" if selected==1e-6 else None)
            if not original_arm or (row["task"],original_arm,seeded,"test") not in ref:
                continue
            k=(3,"sorting","fixed","Fresh",selected,0)
            g=groups[k]
            for panel in ("validation","test"):
                g[panel].setdefault(seeded,ref["sorting",original_arm,seeded,panel])
            g["planned"].add(seeded)
    cd_winners={}
    provisional={}
    for bank in ("A","B"):
        ranked=[(fmean(score(g["validation"],"pass1").values()),k) for k,g in groups.items()
                if k[1:3]==("countdown",bank) and set(g["validation"])==SEEDS["countdown"]]
        # The higher-rate replay candidates were specified for the selection; A's preexisting
        # 1e-6 C remains a frozen reference. B's explicitly trained same-bank control is eligible.
        def training_unresolved(row):
            attempt=latest.get(row["id"],{})
            state=attempt.get("state",row["status"])
            return state in PENDING
        blocked=any(training_unresolved(r) for r in planned
                    if r["task"]=="countdown" and r["candidate_set"]==bank and r["action"]=="train")
        if ranked:
            max_score=max(a for a,k in ranked)
            ties=[k for a,k in ranked if a==max_score]
            outrow=dict(rule=ties[0][3],rate=ties[0][4],mean_validation_pass1=max_score,
                        ties=[{"rule":k[3],"rate":k[4]} for k in ties],parents=groups[ties[0]]["parents"])
            provisional[bank]=outrow
            if len(ties)==1 and not blocked: cd_winners[bank]=outrow

    tests=[]; stage_rows=defaultdict(list); sort_confirm=[]; countdown_confirm=[]; confirmed=[]
    configs_tried={k for k,g in groups.items() if any(r["id"] in latest for r in g["rows"])}
    for k,g in sorted(groups.items(),key=lambda i:str(i[0])):
        priority,task,bank,arm,rate,refresh=k
        name=f"{task} {bank} {arm} {rate:.0e}" if rate else f"{task} {bank} {arm} (rate to select)"
        if refresh: name+=f" refresh {refresh}"
        data=dict(priority=priority,task=task,candidate_set=bank,arm=arm,rate=rate,refresh=refresh,
                  config=name,seeds_planned=sorted(g["planned"]),seeds_finished=sorted(g["validation"]),comparisons={})
        for panel in ("validation","test"):
            values=g[panel]
            data[panel]=dict(means=aggregates(values),per_seed=values)
            for control,base in (("Count",baseline(ref,task,"C",panel)),("Fresh",fresh(k,panel))):
                for m in METRICS:
                    data["comparisons"][f"{panel}_{m}_{control}"]=paired(score(values,m),score(base,m))
        if task=="countdown" and bank=="B":
            same=[v for kk,v in groups.items() if kk[1:5]==("countdown","B","Count",rate)]
            for panel in ("validation","test"):
                for m in METRICS:
                    data["comparisons"][f"{panel}_{m}_same_bank_same_rate_Count"]=paired(
                        score(g[panel],m),score(same[0][panel],m) if same else {})
        rows=data["comparisons"]
        sort_ok=False
        cd_ok=False
        confirmed_ok=False
        if task=="sorting" and bank!="tune" and arm!="Fresh":
            c=rows["test_pass8_Count"]; f=rows["test_pass8_Fresh"]
            sort_ok=c["n"]==5 and f["n"]==5 and c["lo"]>0 and abs(f["mean"])<=10
            # A possible skill claim is allowed below 40% as long as the five-seed gain
            # is positive on the original panel. All possible highlights get relabeling checks.
            c1=rows["test_pass1_Count"]
            skill_candidate=c1["n"]==5 and c1["mean"]>0
            if sort_ok or skill_candidate:
                sort_confirm.append(dict(config=name,rule=arm,rate=rate,refresh=refresh,priority=priority,
                             candidate_set=bank,parents=g["parents"],training_slots=sorted(r["id"] for r in g["rows"]),tracking=sort_ok,skill_candidate=skill_candidate))
            if set(g["confirmation"])==SEEDS[task] and all(("C",s) in confirm_controls for s in SEEDS[task]):
                old=g["confirmation"]
                controls={s:confirm_controls["C",s] for s in SEEDS[task]}
                panel_ids={r["panel_sha256"] for r in list(old.values())+list(controls.values())}
                if len(panel_ids)==1:
                    p=paired({s:r["untouched"]["pass1"] for s,r in old.items()},
                             {s:r["untouched"]["pass1"] for s,r in controls.items()})
                    perms={perm:paired({s:r["validation_permutations"][perm]["pass1"] for s,r in old.items()},
                                       {s:r["validation_permutations"][perm]["pass1"] for s,r in controls.items()})
                           for perm in old[next(iter(old))]["validation_permutations"]}
                    data["confirmation_checks"]={"untouched_pass1_vs_Count":p,"validation_permutation_pass1_vs_Count":perms,
                                               "same_panel_sha256":next(iter(panel_ids))}
                    confirmed_ok=skill_candidate and p["mean"]>0 and all(z["mean"]>0 for z in perms.values())
                    if confirmed_ok: confirmed.append(name+" (pass@1 skill)")
                    matched_fresh={s:r for (a,s),r in confirm_controls.items() if a=="Fresh" and rate==1e-4}
                    for fk,fg in groups.items():
                        if fk[1:4]==("sorting","fixed","Fresh") and fk[4]==rate:
                            matched_fresh.update(fg["confirmation"])
                    if set(matched_fresh)==SEEDS[task] and all(r["panel_sha256"] in panel_ids for r in matched_fresh.values()):
                        cand8={s:r["untouched"]["pass8"] for s,r in old.items()}
                        fc=paired(cand8,{s:r["untouched"]["pass8"] for s,r in matched_fresh.items()})
                        cc=paired(cand8,{s:r["untouched"]["pass8"] for s,r in controls.items()})
                        data["confirmation_checks"].update(untouched_pass8_vs_Fresh=fc,untouched_pass8_vs_Count=cc)
                        if sort_ok and abs(fc["mean"])<=10 and cc["lo"]>0: confirmed.append(name+" (pass@8 tracking)")
        if task=="countdown":
            c=rows["test_pass1_Count"]
            win=cd_winners.get(bank,{})
            cd_ok=win.get("rule")==arm and win.get("rate")==rate and c["n"]==5 and c["lo"]>0
            if cd_ok:
                countdown_confirm.append(dict(config=name,candidate_set=bank,rule=arm,rate=rate,parents=g["parents"]))
                byseed={s:cd_confirm.get((bank,arm,rate,s)) for s in SEEDS[task]}
                control={s:next((r for (b,a,_,ss),r in cd_confirm.items() if b=="control" and a=="C" and ss==s),None) for s in SEEDS[task]}
                if all(byseed.values()) and all(control.values()):
                    h={r["panel_sha256"] for r in [*byseed.values(),*control.values()]}
                    if len(h)==1:
                        diff=paired(score(byseed,"pass1"),score(control,"pass1"))
                        data["confirmation_checks"]={"untouched_pass1_vs_Count":diff,"same_panel_sha256":next(iter(h))}
                        fresh_controls={s:r for (b,a,_,s),r in cd_confirm.items()
                                        if b=="control" and a=="Fresh" and r["panel_sha256"] in h}
                        data["confirmation_checks"]["untouched_pass1_vs_Fresh"]=paired(score(byseed,"pass1"),score(fresh_controls,"pass1"))
                        if diff["lo"]>0: confirmed.append(name)
        data["tracking_criterion"]=sort_ok;data["countdown_criterion"]=cd_ok;data["sorting_skill_confirmed"]=confirmed_ok
        stage_rows[priority].append(data)
        tests.append(data)
    decisions=dict(tuning=tuning,countdown_winners=cd_winners,provisional_countdown_rankings=provisional,
                   sort_confirm=sort_confirm,countdown_confirm=[r["candidate_set"] for r in countdown_confirm],
                   countdown_confirmation_details=countdown_confirm,binding_issues=binding_issues,
                   configurations_tried=len(configs_tried),confirmed=confirmed)
    out.mkdir(parents=True,exist_ok=True)
    ledger=[]
    for r in planned:
        a=latest.get(r["id"],{})
        ledger.append({**r,"effective_status":a.get("state",r["status"]),"effective_reason":a.get("reason",r["reason"])})
    for i in range(1,6):
        rs=stage_rows[i]
        flat=[]
        for r in rs:
            for panel in ("validation","test"):
                for m in METRICS:
                    c=r["comparisons"][f"{panel}_{m}_Count"]; f=r["comparisons"][f"{panel}_{m}_Fresh"]
                    flat.append(dict(configuration=r["config"],panel=panel,metric=m,n=len(r[panel]["per_seed"]),
                                     mean_percent=r[panel]["means"][m],
                                     per_seed_percent=json.dumps({s:round(100*v[m],6) for s,v in r[panel]["per_seed"].items()}),
                                     versus_count_points_95_ci=display_ci(c),versus_fresh_points_95_ci=display_ci(f),
                                     versus_same_bank_same_rate_count_points_95_ci=display_ci(
                                         r["comparisons"].get(f"{panel}_{m}_same_bank_same_rate_Count", {"n":0})) if r["candidate_set"]=="B" else ""))
        if i==2:
            for r in ledger:
                if r["priority"]=="2":
                    flat.append(dict(configuration=r["id"],status=r["effective_status"],reason=r["effective_reason"],
                                     generated_responses=r["generated_responses"],gpu_seconds=r["gpu_seconds"]))
        fields=["configuration","status","reason","generated_responses","gpu_seconds"] if i==2 else ["configuration","panel","metric","n","mean_percent","per_seed_percent","versus_count_points_95_ci","versus_fresh_points_95_ci","versus_same_bank_same_rate_count_points_95_ci"]
        csv_out(out/f"priority-{i}.csv",flat,fields)
    return tests, decisions
