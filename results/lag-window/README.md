# Lag-window validation and held-out test results

- [Test endpoints](test-endpoints.csv) and [paired test comparisons](paired-test-comparisons.csv) report final scores and left-minus-right differences.
- The [Countdown](countdown/) and [sorting](sorting/) job folders hold the original per-puzzle exports. Countdown covers six arms on seeds 101–105. Sorting covers six arms on seeds 201–205 and an exploratory Fresh control on seeds 201–203.
- [Validation endpoints](validation-endpoints.csv) and [paired validation comparisons](paired-validation-comparisons.csv) give the corresponding results for the same checkpoints, arms and seeds. [Validation curves](validation-curves.csv) report pass@1, pass@8, cumulative training responses and tokens at each of the five saved updates per job.

The 62 available test scores were first opened on December 9, 2026. The 63rd, Countdown seed 105 twice-used Count (R2), finished afterward at 2:51 p.m. Eastern. An evaluation-only recovery used the original update-64 checkpoint after the first evaluation timed out. It recorded zero successes in 4,096 draws.

## Reading the comparisons

The prespecified practical threshold was **2 percentage points** of pass@1. The reading rule uses the 95% interval across paired training seeds. A lower bound above zero is **evidence of improvement**. An upper bound below +2 is **incompatible with a ≥2-point gain**. A contrast satisfying neither condition is **unresolved**. A small positive effect can satisfy both conditions.

### Countdown

Assignment-specific improvement required M-match to beat both plain Count (C) and the shuffled control (S-match). Neither paired-seed interval cleared zero. The verdict for **each** primary contrast is **incompatible with a ≥2-point gain**.

| Primary test pass@1 contrast | Difference (pp) | 95% paired-seed interval (pp) | 95% conditional puzzle interval (pp) |
|---|---:|---:|---:|
| M-match minus C | +0.03 | −0.19 to +0.25 | −0.35 to +0.40 |
| M-match minus S-match | +0.10 | −0.36 to +0.55 | −0.34 to +0.53 |

At **8,192 acquired training responses** per seed, Fresh (F32, learning rate 9e-6) reached 37.06% test pass@1 versus 28.22% for Count (1e-6). The paired difference was +8.84 pp (95% seed interval +7.43 to +10.26). Refresh-once (**added Dec 8**) reached 28.46%, a difference from Count of +0.24 pp (−0.51 to +0.99). Twice-used Count reached 1.43% after 64 updates, a difference from Count of −26.79 pp (−30.74 to −22.85).

### Sorting

On test **pass@8**, M-match reached 61.97% versus 32.44% for Count, a gain of +29.53 pp (95% seed interval +29.00 to +30.05). Oracle-match exceeded Oracle-shuffle by +26.91 pp (+24.66 to +29.16).

On **pass@1**, the prespecified selection metric, all three assignment comparisons give **evidence of improvement** across seeds and are **incompatible with a ≥2-point gain**. Each conditional puzzle interval includes zero.

| Test pass@1 contrast | Difference (pp) | 95% paired-seed interval (pp) | 95% conditional puzzle interval (pp) |
|---|---:|---:|---:|
| M-match minus C | +1.20 | +0.93 to +1.47 | −2.89 to +5.40 |
| Oracle-match minus C | +1.20 | +0.91 to +1.49 | −2.85 to +5.35 |
| Oracle-match minus Oracle-shuffle | +1.19 | +0.92 to +1.47 | −2.72 to +5.20 |

Count, SNIS, both multiplier arms (M-match and Oracle-match), and the shuffled control trained at 1e-6. Tuned Fresh trained at 1e-4. Across the five seeds, tuned Fresh averaged 37.78% test pass@1 and 87.15% pass@8. SNIS averaged 32.25% and 55.43%, respectively.

The estimated multiplier (M-match) and exact multiplier (Oracle-match) agree on test accuracy. Estimated minus exact was +0.003 pp on pass@1 (95% seed interval −0.05 to +0.05) and +0.008 pp on pass@8 (−0.13 to +0.15).

Fresh at 1e-6 (**added Dec 7, exploratory**) averaged 32.52% test pass@1 and 62.26% pass@8 on seeds 201–203. On those same three seeds, M-match minus Fresh at 1e-6 was −0.20 pp on pass@1 (95% seed interval −0.25 to −0.16) and −0.46 pp on pass@8 (−2.23 to +1.30).

## Reproducing the tables

From the repository root, run `python scripts/build_lag_window_release.py` in the project environment. It rebuilds all five CSVs from the per-job exports. Endpoint scores are fractions over 128 validation or 256 test puzzles. Countdown estimates pass@8 without replacement from eight validation draws or 16 test draws per puzzle. Sorting computes exact pass@8 as the mean of `1 − (1 − p)⁸` over puzzles with exact solve probability `p`.

- **cohort** identifies an endpoint as `frozen comparison`, `added Dec 8` (Refresh-once), or `added Dec 7, exploratory` (Fresh at 1e-6). The comparison tables use the same labels for the arms involved. Comparisons between frozen arms include the primary contrasts named above and secondary contrasts.
- **evaluation_origin** distinguishes the original evaluation from the recovered evaluation of the same checkpoint. The index records each file’s path, SHA-256 and checkpoint ID.

The comparison tables list signed differences in percentage points in the displayed seed order. The two-sided paired *t* interval uses one difference per seed. The separate 95% percentile bootstrap interval conditions on the trained checkpoints. Within each puzzle-size stratum, it resamples puzzle IDs with replacement, keeping each ID paired across both arms and all seeds. It uses 10,000 resamples with random seed 62352. All sorting puzzles belong to the size-three stratum.
