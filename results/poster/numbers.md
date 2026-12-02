# Poster numbers

Rates are percentages unless the table specifies another unit. Differences between rates are percentage points (pp).

## Matrix test results

The pinned untrained checkpoint scored **11.74% pass@1** (481/4,096 responses) and **43.21% pass@8** on 256 test puzzles with 16 draws per puzzle and sampling seed 101. This single evaluation supplies the descriptive baseline for both gain columns. [results/matrix/untrained-test-baseline.json](../../results/matrix/untrained-test-baseline.json)

### Individual training seeds

Gains are trained minus untrained in percentage points (pp) on the same test panel. [results/matrix/final-test-by-seed.csv](../../results/matrix/final-test-by-seed.csv) · [results/matrix/untrained-test-baseline.json](../../results/matrix/untrained-test-baseline.json)

| Method | Training seed | Test pass@1 | Gain (pp) | Test pass@8 | Gain (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh | 101 | 48.14% | +36.40 | 67.35% | +24.15 |
| Fresh | 102 | 46.66% | +34.91 | 68.85% | +25.65 |
| Fresh | 103 | 46.66% | +34.91 | 66.51% | +23.30 |
| Count | 101 | 29.47% | +17.72 | 56.52% | +13.32 |
| Count | 102 | 30.05% | +18.31 | 57.24% | +14.03 |
| Count | 103 | 31.76% | +20.02 | 55.32% | +12.11 |
| Count | 104 | 29.52% | +17.77 | 56.22% | +13.01 |
| Count | 105 | 27.64% | +15.89 | 54.63% | +11.42 |
| SNIS | 101 | 26.42% | +14.67 | 55.28% | +12.07 |
| SNIS | 102 | 30.93% | +19.19 | 56.59% | +13.39 |
| SNIS | 103 | 30.54% | +18.80 | 54.63% | +11.42 |
| SNIS | 104 | 25.71% | +13.96 | 53.87% | +10.66 |
| SNIS | 105 | 28.17% | +16.43 | 56.61% | +13.40 |
| Uncorrected | 101 | 25.32% | +13.57 | 54.70% | +11.49 |
| Uncorrected | 102 | 28.54% | +16.80 | 55.05% | +11.84 |
| Uncorrected | 103 | 28.83% | +17.09 | 54.93% | +11.72 |

### Across training seeds

Means give each training seed equal weight. SD is the sample standard deviation across seeds in percentage points. [results/matrix/final-test-by-seed.csv](../../results/matrix/final-test-by-seed.csv) · [results/matrix/untrained-test-baseline.json](../../results/matrix/untrained-test-baseline.json)

| Method | Seeds | Mean pass@1 | SD (pp) | Mean gain (pp) | Mean pass@8 | SD (pp) | Mean gain (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 101, 102, 103 | 47.15% | 0.86 | +35.41 | 67.57% | 1.19 | +24.36 |
| Count | 101, 102, 103, 104, 105 | 29.69% | 1.48 | +17.94 | 55.99% | 1.03 | +12.78 |
| SNIS | 101, 102, 103, 104, 105 | 28.35% | 2.36 | +16.61 | 55.40% | 1.21 | +12.19 |
| Uncorrected | 101, 102, 103 | 27.56% | 1.95 | +15.82 | 54.89% | 0.18 | +11.68 |

### Fresh minus Uncorrected

Descriptive paired differences use the training seeds shared by both methods. [results/matrix/final-test-by-seed.csv](../../results/matrix/final-test-by-seed.csv)

| Training seed | Pass@1 difference (pp) | Pass@8 difference (pp) |
| --- | ---: | ---: |
| 101 | +22.83 | +12.66 |
| 102 | +18.12 | +13.81 |
| 103 | +17.82 | +11.58 |
| **Mean** | **+19.59** | **+12.68** |

### Prespecified primary contrast

Final test pass@1, SNIS minus Count within each matched training seed. [results/matrix/primary-result.json](../../results/matrix/primary-result.json)

| Training seed | Paired difference (pp) |
| --- | ---: |
| 101 | -3.05 |
| 102 | +0.88 |
| 103 | -1.22 |
| 104 | -3.81 |
| 105 | +0.54 |
| **Mean** | **-1.33** |

The paired 95% t interval across training seeds was **[-3.93, +1.26] pp**. The paired 95% bootstrap interval across test puzzles, holding the trained checkpoints fixed, was **[-2.09, -0.61] pp** (10,000 resamples). [results/matrix/primary-result.json](../../results/matrix/primary-result.json)

## Learning-rate tuning

Each cell is mean validation pass@1 at updates 64, 80 and 96. Bold marks the frozen rate for each method. [results/matrix/frozen.json](../../results/matrix/frozen.json)

| Learning rate | Fresh | Count | SNIS | Uncorrected |
| --- | ---: | ---: | ---: | ---: |
| 1.5e-7 | 10.71% | 11.04% | 10.45% | 10.12% |
| 3e-7 | 13.05% | 13.87% | 12.08% | 10.71% |
| 1e-6 | 20.90% | **19.99%** | 14.55% | 14.16% |
| 3e-6 | 27.34% | 2.70% | 18.49% | 15.27% |
| 9e-6 | **34.90%** | 14.23% | **20.64%** | **16.67%** |
| **Frozen rate** | 9e-6 | 1e-6 | 9e-6 | 9e-6 |

## Concentration of raw puzzle masses

For each update, the largest share is the largest puzzle mass divided by the sum of the 32 puzzle masses. Each cell is the median of that share across updates and seeds within a method, cycle and lag band. [results/matrix/weight-audit.csv](../../results/matrix/weight-audit.csv)

| Method | Cycle | Lag 0 | Lag 1–3 | Lag 4–15 | Lag 16–31 | Lag 32–63 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Count | 1 | 7.14% | 10.91% | 15.35% | 24.66% | 40.35% |
| Count | 2 | 7.14% | 7.41% | 7.79% | 10.24% | 15.07% |
| SNIS | 1 | 7.14% | 22.84% | 20.60% | 23.76% | 25.69% |
| SNIS | 2 | 8.33% | 12.51% | 14.46% | 18.38% | 19.47% |
| Uncorrected | 1 | 7.69% | 21.82% | 21.62% | 21.52% | 22.64% |
| Uncorrected | 2 | 6.25% | 12.16% | 12.38% | 14.00% | 13.80% |

## Mechanism study · Discovery

### No drift

32 puzzles, 64 candidate batches and 1,000 bootstrap replicates. Each cell gives the estimate and its 95% percentile interval. The fitted scale applies to the method's batch update. The discovery target-to-sampler solve-rate ratio used by the difficulty control is **0.9629972**. [results/mechanism/discovery/summary.json](../../results/mechanism/discovery/summary.json)

| Method | Raw batch error [95% CI] | Scaled batch error [95% CI] | Fitted scale |
|---|---:|---:|---:|
| Count | 0.1322573 [0.1142613, 0.1545722] | 0.008493082 [0.00837298, 0.0134924] | 0.05746012 |
| SNIS | 0.1322573 [0.1142613, 0.1545722] | 0.008493082 [0.00837298, 0.0134924] | 0.05746012 |
| Uncorrected | 0.1322573 [0.1142613, 0.1545722] | 0.008493082 [0.00837298, 0.0134924] | 0.05746012 |
| Count × estimated multiplier | 0.138141 [0.1186566, 0.1672669] | 0.008489318 [0.008378556, 0.01343921] | 0.05643109 |
| Shuffled multipliers | 0.1363177 [0.1172316, 0.1630737] | 0.008496129 [0.008380685, 0.01349813] | 0.05641569 |
| Difficulty only | 0.1375335 [0.1185146, 0.1607699] | 0.008491458 [0.008371471, 0.0134879] | 0.05643347 |

Positive paired differences favor the estimated multiplier. [results/mechanism/discovery/summary.json](../../results/mechanism/discovery/summary.json)

| Paired difference | Outcome | Raw difference [95% CI] | Scaled difference [95% CI] |
|---|---|---:|---:|
| Count − assigned | Batch error | -0.005883672 [-0.02086501, 0.004486033] | 3.763474e-06 [-3.633597e-05, 4.56004e-05] |
| Count − assigned | Even/odd mean-update error product | 0.0001163936 [-0.001129373, 0.001583375] | 1.512183e-05 [-4.613489e-05, 9.646603e-05] |
| Shuffled − assigned | Batch error | -0.001823342 [-0.009551464, 0.004183878] | 6.810317e-06 [-2.983198e-05, 4.94216e-05] |
| Shuffled − assigned | Even/odd mean-update error product | 0.0001210372 [-0.001057556, 0.001450045] | 2.06103e-05 [-3.611344e-05, 8.766318e-05] |

### Induced drift

32 puzzles, 64 candidate batches and 1,000 bootstrap replicates. Each cell gives the estimate and its 95% percentile interval. The fitted scale applies to the method's batch update. The discovery target-to-sampler solve-rate ratio used by the difficulty control is **1.558383**. [results/mechanism/discovery/summary.json](../../results/mechanism/discovery/summary.json)

| Method | Raw batch error [95% CI] | Scaled batch error [95% CI] | Fitted scale |
|---|---:|---:|---:|
| Count | 0.5420656 [0.446712, 0.6580972] | 0.008739505 [0.008372982, 0.01377351] | 0.01961754 |
| SNIS | 0.109063 [0.09419302, 0.129608] | 0.008639975 [0.008271408, 0.0136456] | 0.05288254 |
| Uncorrected | 0.109063 [0.09419302, 0.129608] | 0.008639975 [0.008271408, 0.0136456] | 0.05288254 |
| Count × estimated multiplier | 0.2744032 [0.2311596, 0.344741] | 0.008701121 [0.008338287, 0.01373772] | 0.02987248 |
| Shuffled multipliers | 0.4386685 [0.3631328, 0.5435785] | 0.008743886 [0.008377492, 0.01378351] | 0.02158108 |
| Difficulty only | 0.3926884 [0.3202318, 0.4844294] | 0.008751441 [0.008386926, 0.01379049] | 0.02240195 |
| Known t (benchmark) | 0.2508789 [0.2122542, 0.3042546] | 0.008697917 [0.008329821, 0.01373805] | 0.03143705 |

Positive paired differences favor the estimated multiplier. [results/mechanism/discovery/summary.json](../../results/mechanism/discovery/summary.json)

| Paired difference | Outcome | Raw difference [95% CI] | Scaled difference [95% CI] |
|---|---|---:|---:|
| Count − assigned | Batch error | 0.2676625 [0.2051375, 0.3312238] | 3.838423e-05 [-2.799615e-05, 8.891551e-05] |
| Count − assigned | Even/odd mean-update error product | -0.003728966 [-0.02304361, 0.01016399] | 4.067828e-05 [-5.177807e-05, 0.000124198] |
| Shuffled − assigned | Batch error | 0.1642654 [0.1212925, 0.2130124] | 4.276502e-05 [-1.799904e-05, 9.049244e-05] |
| Shuffled − assigned | Even/odd mean-update error product | -0.003186345 [-0.01589734, 0.006530696] | 5.337799e-05 [-3.184453e-05, 0.0001335239] |


## Mechanism study · Confirmation

### No drift

32 puzzles, 64 candidate batches and 1,000 bootstrap replicates. Each cell gives the estimate and its 95% percentile interval. The fitted scale applies to the method's batch update. The discovery target-to-sampler solve-rate ratio used by the difficulty control is **0.9629972**. [results/mechanism/confirmation/summary.json](../../results/mechanism/confirmation/summary.json)

| Method | Raw batch error [95% CI] | Scaled batch error [95% CI] | Fitted scale |
|---|---:|---:|---:|
| Count | 0.09877031 [0.08366543, 0.1228667] | 0.005573902 [0.005111213, 0.01016553] | 0.05746012 |
| SNIS | 0.09877031 [0.08366543, 0.1228667] | 0.005573902 [0.005111213, 0.01016553] | 0.05746012 |
| Uncorrected | 0.09877031 [0.08366543, 0.1228667] | 0.005573902 [0.005111213, 0.01016553] | 0.05746012 |
| Count × estimated multiplier | 0.09851424 [0.08285325, 0.1271482] | 0.005577385 [0.005116723, 0.01016259] | 0.05643109 |
| Shuffled multipliers | 0.09833123 [0.0827167, 0.1243434] | 0.005571708 [0.005107628, 0.01016972] | 0.05641569 |
| Difficulty only | 0.1021755 [0.08653821, 0.1268377] | 0.005572832 [0.005109923, 0.01016463] | 0.05643347 |

Positive paired differences favor the estimated multiplier. [results/mechanism/confirmation/summary.json](../../results/mechanism/confirmation/summary.json)

| Paired difference | Outcome | Raw difference [95% CI] | Scaled difference [95% CI] |
|---|---|---:|---:|
| Count − assigned | Batch error | 0.0002560697 [-0.01147429, 0.00768512] | -3.482923e-06 [-4.444187e-05, 2.386676e-05] |
| Count − assigned | Even/odd mean-update error product | -0.0001479292 [-0.001157774, 0.0006919846] | -1.61805e-05 [-5.817028e-05, 2.449716e-05] |
| Shuffled − assigned | Batch error | -0.0001830064 [-0.007264977, 0.004643961] | -5.676223e-06 [-4.38106e-05, 2.314546e-05] |
| Shuffled − assigned | Even/odd mean-update error product | -9.19651e-05 [-0.001081408, 0.000850761] | -5.95394e-06 [-4.514466e-05, 3.166707e-05] |

### Induced drift

32 puzzles, 64 candidate batches and 1,000 bootstrap replicates. Each cell gives the estimate and its 95% percentile interval. The fitted scale applies to the method's batch update. The discovery target-to-sampler solve-rate ratio used by the difficulty control is **1.558383**. [results/mechanism/confirmation/summary.json](../../results/mechanism/confirmation/summary.json)

| Method | Raw batch error [95% CI] | Scaled batch error [95% CI] | Fitted scale |
|---|---:|---:|---:|
| Count | 0.4930547 [0.3770442, 0.6408465] | 0.005571839 [0.00508114, 0.00985332] | 0.01961754 |
| SNIS | 0.08436521 [0.06878198, 0.1052268] | 0.005550574 [0.005041923, 0.009845778] | 0.05288254 |
| Uncorrected | 0.08436521 [0.06878198, 0.1052268] | 0.005550574 [0.005041923, 0.009845778] | 0.05288254 |
| Count × estimated multiplier | 0.2627329 [0.2036126, 0.3451368] | 0.005579531 [0.005106618, 0.009848241] | 0.02987248 |
| Shuffled multipliers | 0.4066667 [0.3121292, 0.5243796] | 0.005573356 [0.005081704, 0.009857256] | 0.02158108 |
| Difficulty only | 0.3964059 [0.3035475, 0.5165909] | 0.005580741 [0.005087919, 0.009857741] | 0.02240195 |
| Known t (benchmark) | 0.2566428 [0.1971824, 0.3279201] | 0.005580726 [0.005084743, 0.009856535] | 0.03143705 |

Positive paired differences favor the estimated multiplier. [results/mechanism/confirmation/summary.json](../../results/mechanism/confirmation/summary.json)

| Paired difference | Outcome | Raw difference [95% CI] | Scaled difference [95% CI] |
|---|---|---:|---:|
| Count − assigned | Batch error | 0.2303217 [0.1636878, 0.3053657] | -7.692013e-06 [-5.276296e-05, 3.607707e-05] |
| Count − assigned | Even/odd mean-update error product | 0.001275815 [-0.007900392, 0.01280244] | 3.606695e-05 [-7.444041e-06, 8.951923e-05] |
| Shuffled − assigned | Batch error | 0.1439338 [0.09931608, 0.1959916] | -6.174832e-06 [-5.063388e-05, 3.885654e-05] |
| Shuffled − assigned | Even/odd mean-update error product | 0.0007063302 [-0.005202525, 0.00833298] | 3.787461e-05 [-7.140861e-06, 8.744679e-05] |


### Approved confirmation predictions

**7 of 7 predictions held.** The protocol defines an unresolved difference as a 95% paired interval containing zero. A row with both contrasts lists Count minus assigned first, then shuffled minus assigned. [results/mechanism/predictions.md](../../results/mechanism/predictions.md) · [results/mechanism/confirmation/summary.json](../../results/mechanism/confirmation/summary.json)

| Approved prediction | Verdict | Confirmation estimate [95% CI] or raw-error ranking |
|---|---|---|
| P1 · Induced drift, raw batch error. Count minus assigned is positive and resolved. | Held | +0.2303217 [+0.1636878, +0.3053657] |
| P2 · Induced drift, raw batch error. Shuffled minus assigned is positive and resolved. | Held | +0.1439338 [+0.09931608, +0.1959916] |
| P3 · Induced drift, scaled batch error. Both contrasts are unresolved. | Held | -7.692013e-06 [-5.276296e-05, +3.607707e-05]; -6.174832e-06 [-5.063388e-05, +3.885654e-05] |
| P4 · Induced drift, raw batch error. SNIS and Uncorrected tie for lowest, Count is highest. | Held | SNIS = Uncorrected (0.08436521) < Known t (benchmark) (0.2566428) < Assigned (0.2627329) < Difficulty (0.3964059) < Shuffled (0.4066667) < Count (0.4930547) |
| P5 · Induced drift, mean-update error. Both contrasts are unresolved before and after scaling. | Held | Raw +0.001275815 [-0.007900392, +0.01280244]; +0.0007063302 [-0.005202525, +0.00833298]<br>Scaled +3.606695e-05 [-7.444041e-06, +8.951923e-05]; +3.787461e-05 [-7.140861e-06, +8.744679e-05] |
| P6 · No drift, scaled batch error. Both contrasts are unresolved. | Held | -3.482923e-06 [-4.444187e-05, +2.386676e-05]; -5.676223e-06 [-4.38106e-05, +2.314546e-05] |
| P7 · No drift, raw batch error. Count minus assigned is negative or unresolved. | Held | +0.0002560697 [-0.01147429, +0.00768512] |

Both algebraic checks passed. Among 49,152 rescored confirmation draws, zero had an absolute log weight above 0.01 (maximum 0.0004935489). The analysis recorded file digests for 16 shards after verifying their hashes. Its predictions digest and commit match the approved file, and both columns use exactly the discovery scalars and difficulty ratios. [results/mechanism/confirmation/summary.json](../../results/mechanism/confirmation/summary.json) · [results/mechanism/discovery/frozen.json](../../results/mechanism/discovery/frozen.json) · [results/mechanism/predictions.md](../../results/mechanism/predictions.md) · [src/maxrl/mechanism.py](../../src/maxrl/mechanism.py)


## Genuine-lag screen · discovery

Change in pass@1 is target minus sampler, in percentage points. For each condition the median ESS/K uses puzzles with at least one successful sampler draw (K > 0). Group coverage is the fraction of all nonempty target groups contributed by usable puzzles.

| Trajectory | Lag | Δ pass@1 (pp) | Median ESS/K | Puzzles with K > 0 | Nonempty target groups on usable puzzles | Source files |
|---|---:|---:|---:|---:|---:|---|
| Fresh | 1 | -0.109863 | 0.8818453 | 25 | 694/700 (99.14%) | [results/genuine-lag/fresh-screen/screen.json](../../results/genuine-lag/fresh-screen/screen.json) · [results/genuine-lag/fresh-screen/screen-by-puzzle.csv](../../results/genuine-lag/fresh-screen/screen-by-puzzle.csv) |
| Fresh | 4 | +0.183105 | 0.5861048 | 27 | 665/700 (95.00%) | [results/genuine-lag/fresh-screen/screen.json](../../results/genuine-lag/fresh-screen/screen.json) · [results/genuine-lag/fresh-screen/screen-by-puzzle.csv](../../results/genuine-lag/fresh-screen/screen-by-puzzle.csv) |
| Fresh | 16 | +2.551270 | 0.1727585 | 26 | 0/700 (0.00%) | [results/genuine-lag/fresh-screen/screen.json](../../results/genuine-lag/fresh-screen/screen.json) · [results/genuine-lag/fresh-screen/screen-by-puzzle.csv](../../results/genuine-lag/fresh-screen/screen-by-puzzle.csv) |
| Fresh | 64 | +36.486816 | 0.05579403 | 25 | 0/700 (0.00%) | [results/genuine-lag/fresh-screen/screen.json](../../results/genuine-lag/fresh-screen/screen.json) · [results/genuine-lag/fresh-screen/screen-by-puzzle.csv](../../results/genuine-lag/fresh-screen/screen-by-puzzle.csv) |
| Count trajectory | 64 | +13.183594 | 0.2772864 | 25 | 160/618 (25.89%) | [results/genuine-lag/count-trajectory/screen.json](../../results/genuine-lag/count-trajectory/screen.json) · [results/genuine-lag/count-trajectory/screen-by-puzzle.csv](../../results/genuine-lag/count-trajectory/screen-by-puzzle.csv) |


## Li et al. replication

Step-40 completion accuracy on 64 held-out puzzles, eight draws per puzzle and evaluation seed 0. The separate untrained reference scored 42/512 (8.20%). Li et al. reported 8.2%. [results/midway/li-initial-20261120T205147052161Z-b29ad6c4d540.json](../../results/midway/li-initial-20261120T205147052161Z-b29ad6c4d540.json)

| Step-40 method | Published mean | Our mean | Our sample SD (pp) | Our mean − published (pp) | Within ±5.5 pp? |
|---|---:|---:|---:|---:|:---:|
| Capped IS | 20.9% | 22.40% | 4.71 | +1.50 | Yes |
| Capped IS + score centering | 32.0% | 31.58% | 1.98 | -0.42 | Yes |

The prespecified agreement band applies to each three-seed mean. The sample SD uses three training seeds and denominator 2. [results/replication/protocol.json](../../results/replication/protocol.json) · [results/replication/comparison.json](../../results/replication/comparison.json)

| Training seed | Li capped IS | Our capped IS | Li centered IS | Our centered IS | Our centering gain (pp) |
|---:|---:|---:|---:|---:|---:|
| 0 | 16.99% | 27.34% (140/512) | 30.27% | 32.62% (167/512) | +5.27 |
| 1 | 25.20% | 21.88% (112/512) | 33.79% | 32.81% (168/512) | +10.94 |
| 2 | 20.70% | 17.97% (92/512) | 32.23% | 29.30% (150/512) | +11.33 |

Score centering raised our mean completion accuracy by **9.18 percentage points** (paired 95% training-seed t interval +0.76 to +17.60 pp). [results/replication/authors-step40.json](../../results/replication/authors-step40.json) · [results/replication/comparison.json](../../results/replication/comparison.json) · [results/replication/summary.json](../../results/replication/summary.json)

## Two-prompt toy

Exact enumeration for `rate_large__composition_large`, shared parameters and eight draws per prompt. The angle compares the estimator’s expected update with the expected Fresh update. MSE includes both squared bias and sampling variance.

| Estimator | Angle to expected Fresh update (degrees) | MSE |
|---|---:|---:|
| Fresh | 0.00° | 0.09606 |
| Uncorrected | 63.97° | 0.29875 |
| Count | 6.95° | 4.33178 |
| SNIS | 59.10° | 0.29304 |

[results/toy/moments.csv](../../results/toy/moments.csv) · [docs/toy.md](../../docs/toy.md)

## Compute cost (USD)

| Scope | Recorded cost | Included work and accounting basis |
|---|---:|---|
| Matrix attempts | $686.92 | Worker estimates for 56 attempts. Screen $16.06, tuning $315.22 (includes $3.49 for the preemption), main $324.38, test $31.26. |
| November 30 project-run total | $696.49 | Historical cost table. Pilots, screening, tuning and retries $339.61, main training $325.12, final tests $31.75. |
| November 30 two-workspace meter | $704.02 | Total metered across acarmi and aryehcarmi in the historical snapshot. The after-credit bill was $0.00. |
| Column 3 discovery screen | $13.32 | Metered across the two workspaces. Worker estimates totaled $13.12 (Fresh $10.79, Count fallback $2.33). Spending cap $200. |
| Untrained descriptive test baseline | $1.75 | Separate metered evaluation. Worker estimate $1.7498. |
| Li replication, changxig | $14.33 | $14.2646 for the six H100 apps plus $0.0700 for CPU preparation, metered before credits. Six-worker estimate $14.1616. |

The first three rows overlap. The November 30 project-run total includes matrix work and pilots. The workspace meter covers both accounts at that snapshot. Each workload’s worker estimate and metered amount also cover overlapping usage. **Missing from committed sources:** a separate after-credit bill for column 3, the untrained baseline or Li replication. The Li billing snapshot excludes continuing storage.

[docs/research-log.md](../../docs/research-log.md) · [results/genuine-lag/count-trajectory/README.md](../../results/genuine-lag/count-trajectory/README.md) · [results/matrix/untrained-test-baseline.json](../../results/matrix/untrained-test-baseline.json) · [results/replication/comparison.json](../../results/replication/comparison.json) · [results/replication/billing.json](../../results/replication/billing.json)

## Full-model check · Discovery · eight registered batches

Column 2, 8 batches per panel, scalars fitted on the final RMSNorm layer. [Per-batch statistics](../mechanism/full-model/discovery/summary.json) · [Method and subset definitions](../mechanism/full-model/discovery/README.md)

### Raw batch error

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.4760315 | 351408.3 | 153803.6 | 182294.3 |
| SNIS | 0.1212916 | 72545.41 | 31626.3 | 37095.33 |
| Uncorrected | 0.1212916 | 72545.41 | 31626.3 | 37095.33 |
| Count × estimated multiplier | 0.2607714 | 173572.4 | 75885.73 | 89313.36 |
| Shuffled multipliers | 0.391326 | 285109.8 | 124744.3 | 147923.3 |
| Difficulty only | 0.3427427 | 251394.9 | 110256.8 | 130200.7 |
| Known t (benchmark) | 0.2260825 | 150305.1 | 65819.67 | 77139.02 |

### Batch error with the frozen scalar

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.02417679 | 21787.13 | 9512.161 | 11415.09 |
| SNIS | 0.02394313 | 21128.65 | 9221.4 | 11064.01 |
| Uncorrected | 0.02394313 | 21128.65 | 9221.4 | 11064.01 |
| Count × estimated multiplier | 0.0241534 | 21497.98 | 9383.188 | 11260.89 |
| Shuffled multipliers | 0.0241796 | 21781.36 | 9508.809 | 11412.41 |
| Difficulty only | 0.02419668 | 21788.86 | 9512.052 | 11416.05 |
| Known t (benchmark) | 0.02411765 | 21459.14 | 9366.032 | 11240.09 |

### Raw batch error divided by Uncorrected’s

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 3.924687 | 4.843977 | 4.863157 | 4.914211 |
| SNIS | 1 | 1 | 1 | 1 |
| Uncorrected | 1 | 1 | 1 | 1 |
| Count × estimated multiplier | 2.149955 | 2.392603 | 2.39945 | 2.407672 |
| Shuffled multipliers | 3.226324 | 3.930087 | 3.944323 | 3.987654 |
| Difficulty only | 2.825774 | 3.465345 | 3.486238 | 3.509894 |
| Known t (benchmark) | 1.863959 | 2.071877 | 2.081169 | 2.079481 |

### Cosine between the mean batch update and the reference

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.09273055 | 0.3292565 | 0.3080753 | 0.3405529 |
| SNIS | 0.2466677 | 0.6129008 | 0.6054656 | 0.624152 |
| Uncorrected | 0.2466677 | 0.6129008 | 0.6054656 | 0.624152 |
| Count × estimated multiplier | 0.1160713 | 0.5098639 | 0.4988884 | 0.5226336 |
| Shuffled multipliers | 0.09319265 | 0.3375086 | 0.3177936 | 0.3484286 |
| Difficulty only | 0.07572931 | 0.3377888 | 0.3169243 | 0.3500275 |
| Known t (benchmark) | 0.1343617 | 0.5311986 | 0.5206687 | 0.5442647 |

### Reference split-half cosine

| Comparison | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Alternating four-batch means | 0.1483999 | 0.2557602 | 0.2438197 | 0.2621464 |

## Full-model check · Confirmation · eight registered batches

Column 2, 8 batches per panel, scalars fitted on the final RMSNorm layer. [Per-batch statistics](../mechanism/full-model/confirmation/summary.json) · [Method and subset definitions](../mechanism/full-model/confirmation/README.md)

### Raw batch error

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.3001242 | 234821.5 | 102350.5 | 120579.8 |
| SNIS | 0.07295035 | 46241.62 | 19952.1 | 23880.65 |
| Uncorrected | 0.07295035 | 46241.62 | 19952.1 | 23880.65 |
| Count × estimated multiplier | 0.1449029 | 122330.2 | 53337.61 | 62803.98 |
| Shuffled multipliers | 0.2543467 | 196781.4 | 85730.01 | 101048.7 |
| Difficulty only | 0.2364458 | 186574.6 | 81363.75 | 95783.01 |
| Known t (benchmark) | 0.1436367 | 117510.2 | 51182.84 | 60350.46 |

### Batch error with the frozen scalar

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.02280746 | 17440.24 | 7556.039 | 9241.017 |
| SNIS | 0.02295179 | 17385.4 | 7533.106 | 9211.063 |
| Uncorrected | 0.02295179 | 17385.4 | 7533.106 | 9211.063 |
| Count × estimated multiplier | 0.02283351 | 17406.22 | 7540.148 | 9223.029 |
| Shuffled multipliers | 0.02279311 | 17438.72 | 7555.426 | 9240.043 |
| Difficulty only | 0.02283516 | 17434.98 | 7553.237 | 9238.459 |
| Known t (benchmark) | 0.02286315 | 17390 | 7532.948 | 9214.454 |

### Raw batch error divided by Uncorrected’s

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 4.114088 | 5.078142 | 5.129812 | 5.049268 |
| SNIS | 1 | 1 | 1 | 1 |
| Uncorrected | 1 | 1 | 1 | 1 |
| Count × estimated multiplier | 1.986322 | 2.645456 | 2.673283 | 2.629911 |
| Shuffled multipliers | 3.486572 | 4.255504 | 4.29679 | 4.231403 |
| Difficulty only | 3.241189 | 4.034776 | 4.077953 | 4.010905 |
| Known t (benchmark) | 1.968965 | 2.541221 | 2.565285 | 2.52717 |

### Cosine between the mean batch update and the reference

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.1970154 | 0.4843316 | 0.4941202 | 0.4958875 |
| SNIS | 0.07887255 | 0.502614 | 0.5102341 | 0.5163245 |
| Uncorrected | 0.07887255 | 0.502614 | 0.5102341 | 0.5163245 |
| Count × estimated multiplier | 0.1613508 | 0.4941686 | 0.504783 | 0.5060276 |
| Shuffled multipliers | 0.2103636 | 0.4830634 | 0.4924939 | 0.4948499 |
| Difficulty only | 0.1710542 | 0.4866683 | 0.4974532 | 0.4974049 |
| Known t (benchmark) | 0.1389361 | 0.4961297 | 0.5067049 | 0.5075417 |

### Reference split-half cosine

| Comparison | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Alternating four-batch means | 0.5678443 | 0.4606819 | 0.46527 | 0.4679603 |

## Full-model check · Discovery · all 64 batches, extension of the registered check

Column 2, 64 batches per panel, scalars fitted on the final RMSNorm layer. Brackets give 95% candidate-batch bootstrap intervals with the reference held fixed. [Per-batch statistics](../mechanism/full-model/extension/discovery/summary.json) · [Method and subset definitions](../mechanism/full-model/extension/discovery/README.md)

### Raw batch error

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.5420657 [0.4470451, 0.6681347] | 344013.6 [290344.2, 404998.3] | 147325.3 [123665.6, 173433.9] | 178987.1 [150797.4, 211267.3] |
| SNIS | 0.109063 [0.09334977, 0.1255004] | 65017.93 [58914.99, 71417.59] | 27888.77 [25259.96, 30646.21] | 33712.54 [30522.29, 37049.4] |
| Uncorrected | 0.109063 [0.09334977, 0.1255004] | 65017.93 [58914.99, 71417.59] | 27888.77 [25259.96, 30646.21] | 33712.54 [30522.29, 37049.4] |
| Count × estimated multiplier | 0.2744032 [0.2274832, 0.335063] | 170995.4 [145266.1, 201247.2] | 73349.48 [62380.62, 86379.28] | 88721 [75110.02, 104672.4] |
| Shuffled multipliers | 0.4386685 [0.36254, 0.5396719] | 278068.2 [234920.9, 326583.8] | 119085.3 [100398.7, 140065.8] | 144658.5 [121919, 170182.4] |
| Difficulty only | 0.3926884 [0.3203871, 0.4897411] | 248509.3 [207328.1, 297600.8] | 106479 [88531.04, 127536.1] | 129209 [107504.3, 154862.9] |
| Known t (benchmark) | 0.2508789 [0.2074921, 0.3055509] | 155467.2 [132556.5, 184342.5] | 66727.64 [56919.05, 79076.37] | 80663.26 [68517.21, 95875.8] |

### Batch error with the frozen scalar

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.008739504 [0.008671848, 0.008804535] | 14953.71 [14767.83, 15148.15] | 6685.995 [6600.494, 6774.621] | 7809.822 [7711.907, 7914.618] |
| SNIS | 0.008639973 [0.008536998, 0.008744941] | 14606.97 [14403.23, 14816.22] | 6528.667 [6437.872, 6621.317] | 7629.555 [7519.515, 7741.908] |
| Uncorrected | 0.008639973 [0.008536998, 0.008744941] | 14606.97 [14403.23, 14816.22] | 6528.667 [6437.872, 6621.317] | 7629.555 [7519.515, 7741.908] |
| Count × estimated multiplier | 0.00870112 [0.00861902, 0.008772434] | 14787.42 [14589.36, 14987.63] | 6610.693 [6521.202, 6701.272] | 7722.592 [7617.254, 7830.793] |
| Shuffled multipliers | 0.008743885 [0.008678517, 0.008808101] | 14961.93 [14782.13, 15148.11] | 6689.593 [6605.728, 6773.987] | 7814.273 [7718.343, 7915.974] |
| Difficulty only | 0.00875144 [0.008687477, 0.008816225] | 14972.54 [14791.86, 15161.77] | 6694.471 [6612.372, 6780.1] | 7819.567 [7724.086, 7921.687] |
| Known t (benchmark) | 0.008697916 [0.008617572, 0.008774227] | 14772.49 [14571.36, 14972.61] | 6603.986 [6512.762, 6694.449] | 7714.901 [7608.39, 7824.511] |

### Raw batch error divided by Uncorrected’s

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 4.970206 [4.19311, 5.859721] | 5.291057 [4.708904, 5.894943] | 5.282603 [4.694438, 5.893479] | 5.309215 [4.722417, 5.917494] |
| SNIS | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] |
| Uncorrected | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] |
| Count × estimated multiplier | 2.516006 [2.179468, 2.907271] | 2.629972 [2.357965, 2.902613] | 2.630072 [2.356845, 2.907163] | 2.631692 [2.361679, 2.904206] |
| Shuffled multipliers | 4.022157 [3.395292, 4.737461] | 4.276792 [3.812864, 4.751871] | 4.270009 [3.795144, 4.747509] | 4.29094 [3.817181, 4.764646] |
| Difficulty only | 3.600565 [2.976678, 4.301107] | 3.822166 [3.365061, 4.301471] | 3.817989 [3.356016, 4.300674] | 3.832668 [3.376603, 4.309787] |
| Known t (benchmark) | 2.300312 [2.001945, 2.647374] | 2.391143 [2.148638, 2.650798] | 2.392635 [2.148075, 2.652939] | 2.392678 [2.151728, 2.653158] |

### Cosine between the mean batch update and the reference

We report point estimates because resampling batches adds noise to the mean update and tends to lower its cosine with the fixed reference.

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.7759727 | 0.8943307 | 0.895407 | 0.8991926 |
| SNIS | 0.8614966 | 0.9281013 | 0.9297499 | 0.9308052 |
| Uncorrected | 0.8614966 | 0.9281013 | 0.9297499 | 0.9308052 |
| Count × estimated multiplier | 0.8271549 | 0.9183877 | 0.9193463 | 0.9224637 |
| Shuffled multipliers | 0.7760894 | 0.8926416 | 0.893787 | 0.8974215 |
| Difficulty only | 0.771494 | 0.8950747 | 0.8958204 | 0.9003046 |
| Known t (benchmark) | 0.8387372 | 0.9207431 | 0.9216504 | 0.9246974 |

### Reference split-half cosine

| Comparison | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Even vs odd groups | 0.4652463 | 0.8837917 | 0.88556 | 0.8878359 |

## Full-model check · Confirmation · all 64 batches, extension of the registered check

Column 2, 64 batches per panel, scalars fitted on the final RMSNorm layer. Brackets give 95% candidate-batch bootstrap intervals with the reference held fixed. [Per-batch statistics](../mechanism/full-model/extension/confirmation/summary.json) · [Method and subset definitions](../mechanism/full-model/extension/confirmation/README.md)

### Raw batch error

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.4930547 [0.3755426, 0.6442203] | 244681.6 [207089.9, 280531] | 105112.1 [88745.54, 120571.9] | 126219.7 [106939.9, 144573.3] |
| SNIS | 0.08436521 [0.06851217, 0.1039852] | 43610.62 [39588.26, 47773.24] | 18733.3 [16991.33, 20497.92] | 22502.16 [20460, 24655.43] |
| Uncorrected | 0.08436521 [0.06851217, 0.1039852] | 43610.62 [39588.26, 47773.24] | 18733.3 [16991.33, 20497.92] | 22502.16 [20460, 24655.43] |
| Count × estimated multiplier | 0.262733 [0.2044123, 0.3380045] | 130223.9 [109752.1, 150180.9] | 56010.94 [47159.09, 64606.24] | 67018.13 [56778.2, 77192.08] |
| Shuffled multipliers | 0.4066667 [0.3108178, 0.5257158] | 203138 [172284.2, 232352.6] | 87221.86 [73794.56, 99763.51] | 104815.4 [88907.56, 119947.8] |
| Difficulty only | 0.3964059 [0.3019861, 0.5170565] | 195757.1 [164762.9, 225569.1] | 84120.89 [70731.8, 97057.84] | 100895 [84904.43, 116327.5] |
| Known t (benchmark) | 0.2566428 [0.2002235, 0.3279194] | 126925 [108265.3, 145427.1] | 54587.44 [46411.8, 62678.81] | 65322.37 [55834.71, 74937.3] |

### Batch error with the frozen scalar

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.00557184 [0.005464067, 0.005695012] | 8472.363 [8367.063, 8579.001] | 3771.075 [3720.477, 3819.814] | 4441.469 [4385.891, 4497.519] |
| SNIS | 0.005550575 [0.005416839, 0.005705515] | 8338.389 [8232.423, 8454.355] | 3711.329 [3662.169, 3764.762] | 4370.541 [4314.476, 4431.893] |
| Uncorrected | 0.005550575 [0.005416839, 0.005705515] | 8338.389 [8232.423, 8454.355] | 3711.329 [3662.169, 3764.762] | 4370.541 [4314.476, 4431.893] |
| Count × estimated multiplier | 0.005579532 [0.005460838, 0.0057237] | 8400.021 [8294.406, 8506.304] | 3737.653 [3688.85, 3786.867] | 4403.338 [4347.755, 4460.578] |
| Shuffled multipliers | 0.005573357 [0.005465689, 0.005694464] | 8470.872 [8368.255, 8575.191] | 3770.458 [3721.952, 3818.581] | 4440.561 [4386.226, 4495.537] |
| Difficulty only | 0.005580742 [0.005471234, 0.005704902] | 8476.628 [8370.07, 8583.449] | 3772.715 [3723.328, 3821.666] | 4443.691 [4387.381, 4500.985] |
| Known t (benchmark) | 0.005580726 [0.005453378, 0.005733196] | 8381.835 [8272.542, 8494.197] | 3729.44 [3679.338, 3782.059] | 4393.715 [4335.649, 4453.614] |

### Raw batch error divided by Uncorrected’s

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 5.844289 [4.901924, 6.799398] | 5.610597 [5.014179, 6.13603] | 5.610978 [5.004834, 6.142955] | 5.609228 [5.002634, 6.143658] |
| SNIS | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] |
| Uncorrected | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] |
| Count × estimated multiplier | 3.114233 [2.671551, 3.604497] | 2.986059 [2.686863, 3.240511] | 2.989914 [2.689445, 3.246105] | 2.978298 [2.68563, 3.229287] |
| Shuffled multipliers | 4.820313 [4.067564, 5.600596] | 4.657995 [4.182817, 5.074611] | 4.65598 [4.175878, 5.071707] | 4.658016 [4.176404, 5.086465] |
| Difficulty only | 4.698689 [3.910481, 5.525288] | 4.488748 [3.969169, 4.945043] | 4.490448 [3.968009, 4.951906] | 4.483791 [3.954878, 4.932807] |
| Known t (benchmark) | 3.042046 [2.633196, 3.475431] | 2.910415 [2.632544, 3.150277] | 2.913926 [2.641931, 3.15728] | 2.902938 [2.631714, 3.139799] |

### Cosine between the mean batch update and the reference

We report point estimates because resampling batches adds noise to the mean update and tends to lower its cosine with the fixed reference.

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.7822734 | 0.8800104 | 0.8880179 | 0.8809154 |
| SNIS | 0.8174242 | 0.8963344 | 0.9022223 | 0.8973592 |
| Uncorrected | 0.8174242 | 0.8963344 | 0.9022223 | 0.8973592 |
| Count × estimated multiplier | 0.7909733 | 0.8810606 | 0.8882359 | 0.8822771 |
| Shuffled multipliers | 0.7780987 | 0.8768298 | 0.8848041 | 0.8777067 |
| Difficulty only | 0.7725009 | 0.8756688 | 0.8838255 | 0.8767498 |
| Known t (benchmark) | 0.7963033 | 0.8848367 | 0.8917359 | 0.8861198 |

### Reference split-half cosine

| Comparison | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Even vs odd groups | 0.7265969 | 0.8156076 | 0.816962 | 0.819522 |

### scale refit on each parameter set, exploratory

Each method cell gives its scale fitted on the 64 discovery batches, followed by its scaled batch error on confirmation and the 95% interval. The discovery batch squared norms and inner products with the reference determine the nonnegative least-squares fit in `maxrl.mechanism.fit_scalar`. The paired differences subtract errors within the same confirmation batch. All intervals use the same 1,000 paired candidate-batch resamples with the fitted scales and reference held fixed. The shuffled method uses one scale across all 20 permutations. [Discovery scales](../mechanism/full-model/extension/discovery/refit-scales.json) · [Confirmation estimates](../mechanism/full-model/extension/confirmation/refit-summary.json)

| Method or paired difference | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | s = 0.0196175<br>0.00557184 [0.005464067, 0.005695012] | s = 0.0501723<br>8270.228 [8031.684, 8515.724] | s = 0.0519308<br>3668.323 [3555.033, 3784.037] | s = 0.0508014<br>4332.978 [4205.339, 4465.156] |
| SNIS | s = 0.0528825<br>0.005550575 [0.005416839, 0.005705515] | s = 0.150111<br>8068.955 [7808.442, 8347.792] | s = 0.155793<br>3576.891 [3453.412, 3709.825] | s = 0.15158<br>4224.269 [4084.582, 4373.621] |
| Uncorrected | s = 0.0528825<br>0.005550575 [0.005416839, 0.005705515] | s = 0.150111<br>8068.955 [7808.442, 8347.792] | s = 0.155793<br>3576.891 [3453.412, 3709.825] | s = 0.15158<br>4224.269 [4084.582, 4373.621] |
| Count × estimated multiplier | s = 0.0298725<br>0.005579532 [0.005460838, 0.0057237] | s = 0.0819552<br>8201.917 [7949.8, 8462.325] | s = 0.0848734<br>3634.854 [3516.157, 3755.181] | s = 0.0830165<br>4295.828 [4161.234, 4436.121] |
| Shuffled multipliers | s = 0.0215811<br>0.005573357 [0.005465689, 0.005694464] | s = 0.0555083<br>8269.76 [8038.355, 8506.713] | s = 0.0574719<br>3668.176 [3557.292, 3780.33] | s = 0.0561918<br>4332.464 [4208.871, 4460.496] |
| Difficulty only | s = 0.0224019<br>0.005580742 [0.005471234, 0.005704902] | s = 0.0585193<br>8301.633 [8056.038, 8553.298] | s = 0.0605533<br>3682.23 [3565.43, 3801.013] | s = 0.0593121<br>4349.546 [4218.461, 4485.533] |
| Known t (benchmark) | s = 0.031437<br>0.005580726 [0.005453378, 0.005733196] | s = 0.0870138<br>8204.082 [7941.156, 8468.679] | s = 0.0900742<br>3635.919 [3511.708, 3760.667] | s = 0.0881073<br>4296.728 [4156.843, 4440.091] |
| Count minus assigned | -7.692008e-06 [-4.42874e-05, +2.344259e-05] | +68.31122 [-4.616721, +139.8047] | +33.46872 [-0.528077, +67.28064] | +37.15033 [-2.008939, +76.26643] |
| Shuffled minus assigned | -6.174826e-06 [-4.261581e-05, +2.546133e-05] | +67.8423 [-7.179158, +141.3544] | +33.32202 [-1.988007, +67.6326] | +36.63645 [-3.53774, +76.89488] |
| Count minus Uncorrected | +2.126472e-05 [-4.811593e-05, +8.574772e-05] | +201.2738 [+65.14473, +339.6202] | +91.43159 [+27.49572, +156.7554] | +108.7094 [+37.07457, +183.5118] |
| Assigned minus Uncorrected | +2.895673e-05 [-2.224918e-05, +8.147451e-05] | +132.9626 [+32.14337, +238.3714] | +57.96287 [+10.82102, +108.1801] | +71.55909 [+18.81354, +127.2331] |

The two comparisons with Uncorrected were added after the first version of this table was read. [Confirmation batch moments](../mechanism/full-model/extension/confirmation/summary.json)

## Full-model error split

For raw updates over all parameters, the scatter share is the fraction of batch error due to variation between candidate batches. The error of the average update is measured against each panel’s mean fresh reference. This descriptive split was added after the results were read. [results/mechanism/full-model/extension/split/split.csv](../../results/mechanism/full-model/extension/split/split.csv) · [Split report](../../results/mechanism/full-model/extension/split/README.md)

| Method | Discovery scatter share | Discovery error of average update | Confirmation scatter share | Confirmation error of average update |
|---|---:|---:|---:|---:|
| Count | 98.28% | 5,907.36 | 97.35% | 6,475.38 |
| Count with each puzzle’s own correction | 98.37% | 2,780.88 | 97.54% | 3,209.14 |
| Uncorrected | 95.81% | 2,723.96 | 95.71% | 1,869.12 |
