"""Rebuild the December 9 tables with Python 3 and NumPy. Reads only bundled data."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ARMS = ('C','M-match','S-match','F32','R2','Refresh-once')
SEEDS = range(101,106)
SPLITS = ('validation','test')
# Same pass@1 primary and budget comparisons reported previously on validation.
PAIRS = [('M-match','C'),('M-match','S-match'),('F32','C'),('R2','C'),('Refresh-once','C')]
T95 = {4:2.7764451051977987,3:3.182446305284263}
RECOVERED_JOB = 'cd-105-R2'


def read(path):
    return json.loads(path.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def semantic(obj):
    return sha(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def csvout(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def inputs():
    test=read(HERE/'test-panel.json')['puzzles']
    val=[json.loads(line) for line in (HERE/'validation-panel.jsonl').read_text().splitlines()]
    panels={s:[(r['puzzle_id'],len(r['numbers'])) for r in rows] for s,rows in [('test',test),('validation',val)]}
    check(len(test)==256 and Counter(k for _,k in panels['test'])=={3:114,4:142} and len(val)==128,'panel size')
    check(sha((HERE/'test-panel.json').read_bytes())=='db175098cd23e9260311d7f34d13e91aab35789ddba8e0c2608afc3340bab188','frozen test panel')
    check(all(len({i for i,_ in p})==len(p) for p in panels.values()),'duplicate evaluation puzzle')
    hashes={r['job']:r['sha256'] for r in csv.DictReader((HERE/'provenance.csv').open())}
    plan=read(HERE/'R1-comparison.json')
    handoff=read(HERE/'provenance/a3-handoff.json')
    for r in handoff['files']:
        proof=read(HERE/'provenance'/f"{r['job']}-proof.json")
        check(proof==r and r['sha256']==hashes[r['job']],r['job']+' handoff proof')
    evidence={}
    for seed in SEEDS:
        for arm in ARMS:
            job=f'cd-{seed}-{arm}'; folder=HERE/'raw'/job
            mf=folder/'manifest.json'; manifest=read(mf)
            check((manifest['task'],manifest['seed'],manifest['arm'])==('countdown',seed,arm),job+' manifest')
            if arm=='Refresh-once':check(sha(mf.read_bytes())==plan['manifest_file_sha256'][str(seed)],job+' frozen manifest')
            step=64 if arm=='R2' else 32
            identity=f'lag-window-v1/{semantic(manifest)}/step-{step:06}'
            if job == RECOVERED_JOB:
                receipt = read(HERE/'provenance/cd-105-R2-recovery-receipt.json')
                verified = read(HERE/'provenance/cd-105-R2-checkpoint-verification.json')
                request = read(HERE/'provenance/cd-105-R2-original-request.json')
                step_file = HERE/'provenance/cd-105-R2-step-64.json'
                check(receipt['job'] == receipt['original_job'] == verified['job'] == job
                      and receipt['recovery_type'] == 'evaluation-only', 'recovery identity')
                check(receipt['result_sha256'] == hashes[job] and receipt['step'] == step and
                      receipt['checkpoint_id'] == verified['checkpoint_id'] == identity,
                      'recovery output or checkpoint receipt')
                check(receipt['checkpoint_map_file_sha256'] == verified['map_sha256'] and
                      receipt['resume_marker_sha256'] == verified['resume_sha256'] and
                      receipt['checkpoint_map_sha256'] == semantic(receipt['checkpoint_files']) and
                      len(receipt['checkpoint_files']) == verified['verified_files'],
                      'recovery checkpoint verification')
                check(sha(step_file.read_bytes()) == verified['metrics_sha256'] and
                      semantic(read(step_file)) == receipt['step_record_sha256'] and
                      request['manifest'] == manifest and semantic(request) == receipt['request_sha256'] and
                      receipt['manifest_key'] == semantic(manifest), 'recovery request and step')
                check(receipt['code_sha256'] == request['code_sha256'] and
                      receipt['evaluator_sha256'] == 'fdd2f7f6bb198dc9146ee94c83ed8bdbb39588af2f426fbc084a7f5a944752c6' and
                      receipt['recovery_wrapper_sha256'] == sha((HERE/'provenance/evaluate_recovery.py').read_bytes()) and
                      receipt['puzzles'] == 256 and receipt['draws_per_puzzle'] == 16 and
                      receipt['final_panel_sha256'] == sha((HERE/'test-panel.json').read_bytes()),
                      'recovery evaluator or panel')
            else:
                complete=read(folder/'complete.json')
                check((complete['manifest_key'],complete['step'],complete['checkpoint_id'])==(semantic(manifest),step,identity),job+' receipt')
            for split in SPLITS:
                p=folder/(split+'.json')
                if split=='test':check(sha(p.read_bytes())==hashes[job],job+' source hash')
                r=read(p);panel=panels[split];draws=16 if split=='test' else 8
                budget=40960 if arm in ('M-match','S-match') else 8192
                check((r['step'],r['checkpoint_id'],r['responses'],r['evaluation_responses'])==
                      (step,identity,budget,draws*len(panel)),job+' checkpoint or sample budget')
                check([(x['puzzle_id'],x['size']) for x in r['rows']]==panel,job+' panel order/strata')
                for row in r['rows']:
                    k=round(row['pass1']*draws)
                    p8=1-math.comb(draws-k,8)/math.comb(draws,8) if 0<=k<=draws else float('nan')
                    check(row['pass1']==k/draws and math.isclose(row['pass8'],p8,abs_tol=1e-12),job+' draw count')
                for metric in ('pass1','pass8'):
                    check(math.isclose(statistics.mean(x[metric] for x in r['rows']),r[metric],abs_tol=1e-12),job+' aggregate')
                evidence[split,seed,arm]=r
    check(len(hashes)==30 and len(evidence)==60,'incomplete release')
    return evidence,panels


def intervals(differences):
    avg=statistics.mean(differences); n=len(differences)
    radius=T95[n-1]*statistics.stdev(differences)/math.sqrt(n)
    return avg,avg-radius,avg+radius


def paired_bootstrap(evidence,panel,split,seeds,left,right):
    # Frozen lag_analysis.interval sorts puzzle IDs before sampling strata. All seeds use the same sampled puzzles.
    order=sorted(range(len(panel)),key=lambda i: panel[i][0])
    sizes=np.array([panel[i][1] for i in order])
    arr=np.array([[100*(evidence[split,s,left]['rows'][i]['pass1']-evidence[split,s,right]['rows'][i]['pass1'])
                   for i in order] for s in seeds]).mean(axis=0)
    rng=np.random.default_rng(62352); bootstrap=np.zeros(10000)
    for size in sorted(set(sizes)):
        group=arr[sizes==size]
        bootstrap+=rng.choice(group,size=(len(bootstrap),len(group)),replace=True).sum(axis=1)/len(panel)
    return np.quantile(bootstrap,[.025,.975])


def tables():
    data,panels=inputs()
    rows=[];means=[];perseed=[];paired=[];summary=[];budget=[]
    def seeds_for(split,*arms):
        return [s for s in SEEDS if all((split,s,a) in data for a in arms)]
    for split in SPLITS:
        for s in SEEDS:
            for a in ARMS:
                r=data[split,s,a]
                rows.append(dict(split=split,seed=s,arm=a,step=64 if a=='R2' else 32,
                    status='complete',**{k:r.get(k) for k in ('pass1','pass8','responses','tokens','evaluation_responses')}))
        for a in ARMS:
            ss=seeds_for(split,a)
            means.append(dict(split=split,arm=a,n=len(ss),seeds=' '.join(map(str,ss)),
                              **{m:statistics.mean(data[split,s,a][m] for s in ss) for m in ('pass1','pass8')}))
        cohort=['C','F32','R2','Refresh-once']; common=seeds_for(split,*cohort)
        for a in cohort:
            budget.append(dict(split=split,arm=a,responses=8192,local_update=64 if a=='R2' else 32,n=len(common),seeds=' '.join(map(str,common)),
                          **{m:statistics.mean(data[split,s,a][m] for s in common) for m in ('pass1','pass8','tokens')}))
        for left,right in PAIRS:
            ss=seeds_for(split,left,right)
            for metric in (('pass1',) if left=='Refresh-once' else ('pass1','pass8')):
                diffs=[]
                for s in ss:
                    l=data[split,s,left][metric];r=data[split,s,right][metric];diff=100*(l-r)
                    perseed.append(dict(split=split,left=left,right=right,metric=metric,seed=s,left_fraction=l,right_fraction=r,difference_pp=diff))
                    diffs.append(diff)
                avg,lo,hi=intervals(diffs)
                plo,phi=paired_bootstrap(data,panels[split],split,ss,left,right) if left=='M-match' and metric=='pass1' else ('','')
                paired.append(dict(split=split,left=left,right=right,metric=metric,n=len(ss),seeds=' '.join(map(str,ss)),
                                   mean_pp=avg,lower95_pp=lo,upper95_pp=hi,puzzle_lower95_pp=plo,puzzle_upper95_pp=phi))
    for res in [r for r in paired if r['split']=='test']:
        left=res['left'];right=res['right'];m=res['metric'];ss=[int(x) for x in res['seeds'].split()]
        v=[100*(data['validation',s,left][m]-data['validation',s,right][m]) for s in ss]
        avg,lo,hi=intervals(v)
        test=res['mean_pp'];testlo=res['lower95_pp'];testhi=res['upper95_pp']
        summary.append(dict(left=left,right=right,metric=m,paired_seeds=res['seeds'],
            validation_mean_pp=avg,validation_lower95_pp=lo,validation_upper95_pp=hi,test_mean_pp=test,test_lower95_pp=testlo,
            test_upper95_pp=testhi,direction_changed=bool(np.sign(avg)!=np.sign(test)),zero_inclusion_changed=(lo<=0<=hi)!=(testlo<=0<=testhi)))
    for name,arr in [('endpoints.csv',rows),('arm-means.csv',means),('paired-by-seed.csv',perseed),('paired-summary.csv',paired),
                     ('validation-test-comparison.csv',summary),('equal-budget.csv',budget)]:csvout(name,arr)
    pred=[dict(split=r['split'],n=r['n'],mean_pp=r['mean_pp'],lower95_pp=r['lower95_pp'],upper95_pp=r['upper95_pp'],
               point_estimate_within_one_pp=abs(r['mean_pp'])<=1,
               interval_entirely_within_one_pp=(r['lower95_pp']>=-1 and r['upper95_pp']<=1))
          for r in paired if r['left']=='Refresh-once']
    csvout('R1-prediction.csv',pred)
    return means,paired,summary,pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="Archived Countdown release directory with raw/, panels, manifests and provenance.")
    parser.add_argument("--output", type=Path, default=REPO / "results/lag-window/analysis/countdown")
    args = parser.parse_args()
    HERE, OUT = args.records, args.output
    OUT.mkdir(parents=True, exist_ok=True)
    tables()
