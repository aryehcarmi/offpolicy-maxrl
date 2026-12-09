"""CPU analysis of Countdown M-match from archived validation and 16+16 probe records."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
from lag_probe_repeatability import SEEDS, checked_json, load_updates
from maxrl.mechanism import availability

T_CRITICAL_4 = 2.7764451051977987


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)


def paired_validation(seed):
    by_arm = {}
    for arm in ("M-match", "S-match"):
        job = f"cd-{seed}-{arm}"
        receipt = json.loads((ROOT / "result-receipts" / (job + ".json")).read_bytes())
        key = f"jobs/{job}/validation/000032.json"
        val = checked_json(ROOT / key, receipt["files"][key])
        if val["step"] != 32 or val["evaluation_responses"] != 1024:
            raise ValueError(f"Wrong validation endpoint for {job}")
        if val["checkpoint_id"] != f"lag-window-v1/{receipt['manifest_key']}/step-000032":
            raise ValueError(f"Wrong checkpoint for {job}")
        panel = tuple(r["puzzle_id"] for r in val["rows"])
        if len(set(panel)) != 128 or not np.isclose(val["pass1"], np.mean([r["pass1"] for r in val["rows"]])):
            raise ValueError(f"Invalid validation panel for {job}")
        by_arm[arm] = val["pass1"], panel
    assigned, shuffled = by_arm["M-match"], by_arm["S-match"]
    if assigned[1] != shuffled[1]:
        raise ValueError(f"Seed {seed} validation panels differ")
    return dict(seed=seed, assigned_pass1=assigned[0], shuffled_pass1=shuffled[0],
                difference_pp=100 * (assigned[0] - shuffled[0]))


def hypergeom_moments():
    """Moments for a single side given observed k, integrating every complementary 8+8 split."""
    z = np.log(availability(np.arange(9) / 8))
    moments = []
    for k in range(17):
        i = np.arange(max(0, k - 8), min(k, 8) + 1)
        probability = np.array([math.comb(k, j) * math.comb(16 - k, 8 - j) / math.comb(16, 8) for j in i])
        first, second = z[i], z[k - i]
        center = np.dot(probability, first)
        assert np.isclose(probability.sum(), 1) and np.isclose(center, np.dot(probability, second))
        var = np.dot(probability, (first - center) ** 2)
        cov = np.dot(probability, (first - center) * (second - center))
        moments.append([center, var, cov])
    return np.array(moments)


def plugin_binomial_variance():
    """Finite-sample log availability variance with true p approximated by observed k/16."""
    z = np.log(availability(np.arange(17) / 16))
    values = []
    for p in np.arange(17) / 16:
        prob = np.array([math.comb(16, j) * p ** j * (1 - p) ** (16 - j) for j in range(17)])
        center = np.dot(prob, z)
        values.append(np.dot(prob, (z - center) ** 2))
    return np.array(values)


MOMENTS = hypergeom_moments()
PLUGIN = plugin_binomial_variance()


def variance_components(group):
    old = np.array([row.old_successes for row in group])
    new = np.array([row.current_successes for row in group])
    # Old and current probes are drawn separately. Independent split randomizations
    # make the conditional covariance additive in the two log availability terms.
    means = MOMENTS[new, 0] - MOMENTS[old, 0]
    single_var = MOMENTS[new, 1] + MOMENTS[old, 1]
    complement_cov = MOMENTS[new, 2] + MOMENTS[old, 2]
    signal = float(np.var(means, ddof=1) + np.mean(complement_cov))
    noise8 = float(np.mean(single_var - complement_cov))
    full_var = float(np.var(np.log([row.saved_multiplier for row in group]), ddof=1))
    return dict(half_cov_signal=signal, sampling_var_8=noise8, saved_full_var_16=full_var,
                sampling_var_16_from_full_minus_signal=full_var - signal,
                sampling_var_16_from_inverse_n=noise8 / 2,
                sampling_var_16_binomial_plugin=float(np.mean(PLUGIN[new] + PLUGIN[old])))


def coefficient_mass(active, record):
    """Return exact total variation when identified, and a distribution-free upper bound otherwise."""
    scalars = np.array([r.saved_multiplier for r in active])
    if not len(scalars):
        return dict(exact_mass_share_moved=None, upper_bound_share=None, equal_active_mass_sensitivity=None, mass_status="no successful candidates")
    low, high = np.sqrt(min(scalars)), np.sqrt(max(scalars))
    bound = float((high - low) / (high + low))
    sensitivity = float(np.sum(abs(scalars / scalars.sum() - 1 / len(scalars))) / 2)
    if bound == 0:
        return dict(exact_mass_share_moved=0., upper_bound_share=0., equal_active_mass_sensitivity=sensitivity, mass_status="identical active multipliers")
    weights = record["successful_weights"]
    if weights["max"]["log_weight"] == weights["min"]["log_weight"]:
        return dict(exact_mass_share_moved=sensitivity, upper_bound_share=bound, equal_active_mass_sensitivity=sensitivity, mass_status="identical success weights")
    return dict(exact_mass_share_moved=None, upper_bound_share=bound, equal_active_mass_sensitivity=sensitivity, mass_status="per-response weights unavailable")


def interval(values):
    a = np.array(values, dtype=float)
    if a.size != 5 or not np.isfinite(a).all():
        raise ValueError("Expected five complete finite seed estimates")
    mean = float(np.mean(a))
    half = float(T_CRITICAL_4 * np.std(a, ddof=1) / math.sqrt(5))
    return mean, mean - half, mean + half


VARIANCE_FIELDS = ("half_cov_signal", "sampling_var_8", "saved_full_var_16",
                   "sampling_var_16_from_full_minus_signal", "sampling_var_16_from_inverse_n",
                   "sampling_var_16_binomial_plugin")


def derived(signal, noise):
    if signal <= 0:
        return None, None
    return signal / (signal + noise), math.ceil(8 * noise / signal)


def main():
    validation, updates, seed_rows, mass_rows, pooled = [], [], [], [], []
    for seed in SEEDS:
        validation.append(paired_validation(seed))
        for group in load_updates(ROOT, seed):
            update = group[0].update
            active = [r for r in group if r.candidate_successes > 0]
            step = ROOT / "jobs" / f"cd-{seed}-M-match" / "steps" / f"{update:06d}" / "metrics.json"
            mass_rows.append(dict(seed=seed, update=update, active_puzzles=len(active),
                                  **coefficient_mass(active, json.loads(step.read_bytes()))))
            for name, rows in (("all", group), ("K>0", active)):
                saved = np.log([r.saved_multiplier for r in rows])
                measures = variance_components(rows) if len(rows) >= 2 else dict.fromkeys(VARIANCE_FIELDS)
                updates.append(dict(seed=seed, update=update, population=name, puzzles=len(rows),
                                    mean_log_multiplier=float(np.mean(saved)) if len(rows) else None,
                                    common_factor=float(np.exp(np.mean(saved))) if len(rows) else None,
                                    **measures))
        for name in ("all", "K>0"):
            subset = [r for r in updates if r["seed"] == seed and r["population"] == name]
            cov_rows = [r for r in subset if r["half_cov_signal"] is not None]
            means = {k: float(np.mean([r[k] for r in cov_rows])) for k in VARIANCE_FIELDS}
            common = [r["mean_log_multiplier"] for r in subset if r["mean_log_multiplier"] is not None]
            reliability, required = derived(means["half_cov_signal"], means["sampling_var_8"])
            seed_rows.append(dict(seed=seed, population=name, updates_observed=len(subset),
                                  updates_in_variances=len(cov_rows), puzzle_groups=sum(r["puzzles"] for r in subset),
                                  mean_log_multiplier=float(np.mean(common)), **means,
                                  reliability_8_model=reliability, probes_per_side_for_0_5_model=required))
    def pool(population, quantity, values):
        est, low, high = interval(values)
        pooled.append(dict(population=population, quantity=quantity, seeds=5,
                           estimate=est, paired_or_seed_t95_low=low, paired_or_seed_t95_high=high))
        return est, low, high
    delta = pool("validation", "assigned_minus_shuffled_pp", [r["difference_pp"] for r in validation])
    mass_summary = []
    for seed in SEEDS:
        sub = [r for r in mass_rows if r["seed"] == seed and r["upper_bound_share"] is not None]
        mass_summary.append(dict(seed=seed, updates=len(sub),
                                 updates_with_identified_mass=sum(r["exact_mass_share_moved"] is not None for r in sub),
                                 upper_bound_share=float(np.mean([r["upper_bound_share"] for r in sub])),
                                 equal_active_mass_sensitivity=float(np.mean([r["equal_active_mass_sensitivity"] for r in sub]))))
    for k in ("upper_bound_share", "equal_active_mass_sensitivity"):
        pool("K>0", k, [r[k] for r in mass_summary])
    write_csv("mass-per-seed.csv", mass_summary)
    derived_rows = []
    for name in ("all", "K>0"):
        sub = [r for r in seed_rows if r["population"] == name]
        values = {k: pool(name, k, [r[k] for r in sub]) for k in ("mean_log_multiplier", *VARIANCE_FIELDS)}
        signal, low, high = values["half_cov_signal"]
        noise8 = values["sampling_var_8"][0]
        reliability, n = derived(signal, noise8)
        derived_rows.append(dict(population=name, reliability_8_model=reliability,
                                 probes_per_side_for_0_5_model=n,
                                 signal_t95_includes_zero=low <= 0 <= high))
    for filename, rows in (("paired-validation.csv",validation),("per-update.csv",updates),
                           ("coefficient-mass.csv",mass_rows),("per-seed.csv",seed_rows),
                           ("five-seed-intervals.csv",pooled),("reliability.csv",derived_rows)):
        write_csv(filename,rows)
    print("Validation M-match minus S-match, percentage points (mean, low, high)", delta)
    print("Updates with identified exact coefficient mass", sum(r["exact_mass_share_moved"] is not None for r in mass_rows),
          "of", len(mass_rows))
    for r in pooled:
        if r["quantity"] in ("half_cov_signal", "sampling_var_8", "sampling_var_16_from_full_minus_signal"):
            print(r)
    print(derived_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="Saved experiment workspace containing the jobs and training exports.")
    parser.add_argument("--output", type=Path, default=REPO / "results/lag-window/analysis/countdown/A3")
    args = parser.parse_args()
    ROOT, OUT = args.workspace.resolve(), args.output
    OUT.mkdir(parents=True, exist_ok=True)
    main()
