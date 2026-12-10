"""Check sorting validation by median label and bound candidate successes from saved training steps."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

REPO = Path(__file__).resolve().parents[1]
WORK = REPO / 'study-records'
sys.path[:0] = [str(REPO), str(REPO / 'src')]

from maxrl.lag_data import stable_json
from maxrl.lag_engine import RunManifest
from maxrl.lag_sort import make_splits
from scripts.lag_sort_readout import validate_snapshot
from tools.sorting_fresh import control as fresh

ORDERS = [''.join(p) for p in itertools.permutations('ABC')]
ORDER_FIELDS = ['p_' + s for s in ORDERS]
ARMS = ('C', 'Fresh', 'SNIS', 'M-match', 'Oracle-match', 'Oracle-shuffle')
CHECK = ('SNIS', 'M-match', 'Oracle-match')


def read(p):
    return json.loads(p.read_bytes())


def write(name, rows):
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def manifests():
    for path in sorted((WORK / 'jobs').glob('sort-*/manifest.json')):
        if path.parent.name != 'sort-calibrate':
            yield path.parent.name, RunManifest(**read(path))


def train_counts(name, manifest, train, validation_ids):
    candidates = groups_a = lower = upper = 0
    steps = []
    for path in sorted((WORK / 'jobs' / name / 'steps').glob('*/metrics.json')):
        m = read(path)
        ids = m['puzzle_ids']
        assert int(path.parent.name) == m['step'] and m['manifest_key'] == manifest.key
        assert len(ids) == len(set(ids)) == 32 and m['added_responses'] in (256, 1280)
        assert set(ids) <= train.keys() and not (set(ids) & validation_ids)
        a = sum(train[i] == 'A' for i in ids)
        groups_a += a
        candidates += len(ids)*8
        z, o = (m[k]*len(ids) for k in ('zero_success_frequency', 'one_success_frequency'))
        assert z.is_integer() and o.is_integer() and z + o <= len(ids)
        multi = len(ids) - int(z + o)
        # Allocate batch strata (K=0, K=1, 2<=K<=8) to the A groups.
        lower += max(0, a-z) + max(0, a-z-o)
        upper += 8*min(a, multi) + min(max(0, a-multi), o)
        steps.append(m['step'])
    return dict(job=name, seed=manifest.seed, arm=manifest.arm, tuning_lr=manifest.lr,
                steps_with_metrics=len(steps), planned_steps=manifest.end, candidate_draws=candidates,
                median_A_groups=groups_a, median_A_candidate_draws=8*groups_a,
                exact_A_successes=(int(lower) if steps and lower == upper else None),
                lower_bound_A_successes=int(lower) if steps else None,
                upper_bound_A_successes=int(upper) if steps else None,
                successes_on_literal_45_validation_ids=0 if steps else None,
                coverage='all updates' if len(steps)==manifest.end else 'partial' if steps else 'no records')


def main():
    splits = make_splits(3)
    calibration = read(WORK / 'jobs/sort-calibrate/calibration.json')
    labels = {}
    for which in ('train', 'validation'):
        panel = splits[which]
        assert hashlib.sha256(stable_json([p.numbers for p in panel])).hexdigest() == calibration['split_sha256'][which]
        labels[which] = {p.puzzle_id:p.solutions[0][1] for p in panel}
        assert len(labels[which]) == len(panel)
    val = labels['validation']
    assert Counter(val.values()) == dict(A=45, B=43, C=40)
    assert not (val.keys() & labels['train'].keys())
    a_ids = {i for i in val if val[i]=='A'}
    endpoints, matches, members, counts, references = [], [], [], [], []
    pool = defaultdict(list)
    for name, manifest in manifests():
        is_tuning = manifest.seed == 17
        for step in (0,64):
            p = WORK / 'jobs' / name / 'validation' / f'{step:06}.json'
            row = dict(job=name,seed=manifest.seed,arm=fresh.SERIES if name.endswith('Fresh-1e-6') else manifest.arm,
                       tuning_lr=manifest.lr,update=step)
            if not p.is_file():
                endpoints.append({**row, 'status':'outside 32-update tuning protocol' if is_tuning and step==64 else 'export unavailable'})
                if not is_tuning and manifest.arm in CHECK and step==64:
                    matches.append({**row,'status':'export unavailable'})
                continue
            d = read(p)
            prob = validate_snapshot(d, manifest, step, val)
            assert all(set(r)=={'size','puzzle_id','pass1','pass8'} for r in d['rows'])
            below = {i for i, v in prob.items() if v<.01}
            means = {f'mean_p_{l}':fmean(prob[k] for k in val if val[k]==l) for l in 'ABC'}
            endpoints.append({**row,'status':'observed',**means,'pass1':d['pass1'],'pass8':d['pass8'],
                              **dict.fromkeys(ORDER_FIELDS), 'order_probability_status':'six path probabilities unrecorded',
                              'validation_file':str(p.relative_to(WORK))})
            if not is_tuning:
                pool[row['arm'],step].append((manifest.seed,means))
            if not is_tuning and manifest.arm in CHECK and step==64:
                matches.append({**row,'status':'observed','under_1pct':len(below),'median_A_count':len(a_ids),
                                'overlap':len(below & a_ids),'outside_A_under_1pct':len(below-a_ids),
                                'A_at_or_above_1pct':len(a_ids-below),'identical':below==a_ids})
                members.extend(dict(job=name,puzzle_id=i,median_label=val[i],solve_p=prob[i],
                                    below_1pct=i in below) for i in sorted(val))
        if manifest.arm!='Fresh':
            counts.append(train_counts(name,manifest,labels['train'],set(val)))
    for name,weights in [('fixed '+p,{p:1.0}) for p in ORDERS] + [
            ('even B/C mix (ABC and ACB)',{'ABC':.5,'ACB':.5}),
            ('uniform over all six',dict.fromkeys(ORDERS,1/6))]:
        class_mass = {l:math.fsum(w for order,w in weights.items() if order[1]==l) for l in 'ABC'}
        per_puzzle = [class_mass[l] for l in val.values()]
        references.append(dict(policy=name,**{f'mean_p_{l}':x for l,x in class_mass.items()},
                               pass1=fmean(per_puzzle),pass8=fmean(1-(1-p)**8 for p in per_puzzle),
                               **{'p_'+p:weights.get(p,0.) for p in ORDERS}))
    write('endpoint-by-label.csv',endpoints)
    write('reference-policies.csv',references)
    write('under-one-percent.csv',matches)
    write('puzzle-id-check.csv',members)
    write('stale-candidate-counts.csv',counts)
    write('pooled-by-arm.csv', [dict(arm=arm,update=step,n_seeds=len(items),seeds=','.join(str(s) for s,_ in items),
                                      **{k:fmean(means[k] for _,means in items) for k in ('mean_p_A','mean_p_B','mean_p_C')})
                                 for (arm,step),items in sorted(pool.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Write regenerated tables to this directory.")
    OUT = parser.parse_args().output
    OUT.mkdir(parents=True, exist_ok=True)
    main()
