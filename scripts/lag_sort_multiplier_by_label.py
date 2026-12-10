"""Sorting M-match, using only saved training metrics and the original panel."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'study-records'
sys.path.insert(0, str(REPO / 'src'))
from maxrl.lag_data import stable_json
from maxrl.lag_sort import make_splits
from maxrl.mechanism import multiplier


def mean_reciprocal(k):
    """Exact E[1/(1+H)] with H drawn without replacement from 16 including k successes."""
    terms = [(h, math.comb(k,h)*math.comb(16-k,7-h)) for h in range(max(0, k-9),min(7,k)+1)]
    assert sum(w for h,w in terms) == math.comb(16,7)
    return math.fsum(w/(1+h) for h,w in terms) / math.comb(16,7)


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    read = lambda p: json.loads(p.read_bytes())
    train = make_splits(3)['train']
    assert hashlib.sha256(stable_json([p.numbers for p in train])).hexdigest() == read(ROOT / 'jobs/sort-calibrate/calibration.json')['split_sha256']['train']
    labels = {p.puzzle_id:p.solutions[0][1] for p in train}
    rows = []
    group_by = defaultdict(list)
    for seed in range(201,206):
        name = f'sort-{seed}-M-match'
        metrics = {int(p.parent.name):read(p) for p in (ROOT/'jobs'/name/'steps').glob('*/metrics.json')}
        assert sorted(metrics)==list(range(1, max(metrics)+1))
        for step, m in sorted(metrics.items()):
            ids = m['puzzle_ids']
            d = m['diagnostics']
            assert len(set(ids))==32 and d['assignment']==list(range(32))
            oracle = multiplier(d['exact_current_rates'], d['exact_old_rates'])
            assert m['added_responses'] == (256 if step == 1 else 1280)
            assert m['current_probes'] == (step - 1) * 512 == m['old_probes']
            for idx, key in enumerate(ids):
                measured = d['applied_multipliers'][idx]
                cur = d['current_rates'][idx]
                h = None if step==1 else round(16*cur)
                old = None if step==1 else round(16*d['old_rates'][idx])
                if h is not None:
                    assert h/16==cur and old/16==d['old_rates'][idx]
                availability = None if h is None else mean_reciprocal(h)
                row = dict(seed=seed,update=step,puzzle_id=key,median_label=labels[key],correct_current_probes_of_16=h,
                           correct_old_probes_of_16=old,
                           E_factor_per_candidate_success=availability,estimated_multiplier=measured,
                           exact_multiplier=float(oracle[idx]),absolute_estimation_error=abs(measured-float(oracle[idx])))
                rows.append(row)
                for group in [(seed,labels[key]),('all',labels[key])]:
                    group_by[group].append(row)
    write(OUT/'per-puzzle-conditional.csv',rows)
    stats=[]
    for (seed,label),r in group_by.items():
        h=[x for x in r if x['correct_current_probes_of_16'] is not None]
        stats.append(dict(seed=seed,median_label=label,all_saved_groups=len(r),probed_groups=len(h),
                          old_probe_successes=sum(x['correct_old_probes_of_16'] for x in h),
                          current_probe_successes=sum(x['correct_current_probes_of_16'] for x in h),
                          mean_E_factor_per_candidate_success=fmean(x['E_factor_per_candidate_success'] for x in h),
                          mean_estimated_multiplier=fmean(x['estimated_multiplier'] for x in h),
                          mean_exact_multiplier=fmean(x['exact_multiplier'] for x in h),
                          mean_absolute_estimation_error=fmean(x['absolute_estimation_error'] for x in h)))
    write(OUT/'per-class-conditional.csv',stats)
    assert mean_reciprocal(0)==1 and mean_reciprocal(16)==1/8


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Write regenerated tables to this directory.")
    OUT = parser.parse_args().output
    OUT.mkdir(parents=True, exist_ok=True)
    main()
