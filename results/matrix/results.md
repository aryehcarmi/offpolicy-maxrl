# Countdown research results

**Matrix collection snapshot • 2026-11-30 15:14:07 UTC**

All 16 main training runs and all 16 held-out tests finished. On the prespecified endpoint, SNIS averaged **28.35%** held-out pass@1 and Count **29.69%**. The five-seed difference was **−1.33 percentage points**. The separate six-run Li replication reproduced both published method means within its prespecified tolerance.

This update supersedes the November 30 05:12 UTC matrix snapshot, which had 10 completed main runs and all tests pending. Every earlier observed validation pass@1 and pass@8 value agrees with the final collected files. All planned matrix measurements are now available.

## Controlled experiment • final held-out test

Each step-128 checkpoint was evaluated on the same 256 Countdown puzzles with 16 responses per puzzle. The primary comparison pairs SNIS and Count by training seed. Means give equal weight to each seed. Fresh and Uncorrected have three prespecified seeds. The final column below puts all four methods on those same three seeds.

| Method | Training seeds | Mean test pass@1 | Mean test pass@8 | Test pass@1 on seeds 101–103 |
| --- | --- | --- | --- | --- |
| Fresh | 101–103 | 47.15% | 67.57% | 47.15% |
| Uncorrected | 101–103 | 27.56% | 54.89% | 27.56% |
| Count | 101–105 | 29.69% | 55.99% | 30.43% |
| SNIS | 101–105 | 28.35% | 55.40% | 29.30% |

The paired differences in percentage points were 101 (−3.05), 102 (+0.88), 103 (−1.22), 104 (−3.81), 105 (+0.54). The paired 95% t interval across the five training seeds was **−3.93 to +1.26 points**. It crosses zero, so the direction of the effect across training seeds remains uncertain. A size-stratified paired puzzle bootstrap gave **−2.09 to −0.61 points** (10,000 resamples). This interval measures uncertainty across puzzles conditional on these trained checkpoints. Fresh had the highest test pass@1 on each of the three seeds shared by all four methods. [Comparison implementation](../../src/maxrl/compare.py)

On the same test panel, the pinned untrained checkpoint scored **11.74% pass@1** (481/4,096 responses) and **43.21% pass@8** in a separate evaluation with sampling seed 101. The answer breakdown reports response lengths, complete answers and cutoffs for the baseline and each trained checkpoint. [Untrained baseline](untrained-test-baseline.json) · [Answer breakdown](answer-breakdown.md)

### Final checkpoint by method and seed

Validation used 128 puzzles with eight responses per puzzle. Test metrics in the last two columns use the separate held-out panel. The CSV links each result to its attempt ID, commit and learning rate.

| Workspace | Method | Seed | Main status | Validation pass@1 | Validation pass@8 | Test status | Test pass@1 | Test pass@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| acarmi | Fresh | 101 | done | 39.75% | 62.50% | done | 48.14% | 67.35% |
| acarmi | Fresh | 102 | done | 36.62% | 61.72% | done | 46.66% | 68.85% |
| acarmi | Fresh | 103 | done | 40.04% | 57.81% | done | 46.66% | 66.51% |
| acarmi | Uncorrected | 101 | done | 21.29% | 43.75% | done | 25.32% | 54.70% |
| acarmi | Uncorrected | 102 | done | 22.46% | 46.09% | done | 28.54% | 55.05% |
| acarmi | Uncorrected | 103 | done | 21.19% | 43.75% | done | 28.83% | 54.93% |
| aryehcarmi | Count | 101 | done | 24.51% | 46.88% | done | 29.47% | 56.52% |
| aryehcarmi | Count | 102 | done | 24.22% | 48.44% | done | 30.05% | 57.24% |
| aryehcarmi | Count | 103 | done | 22.85% | 43.75% | done | 31.76% | 55.32% |
| aryehcarmi | Count | 104 | done | 24.22% | 42.97% | done | 29.52% | 56.22% |
| aryehcarmi | Count | 105 | done | 21.88% | 45.31% | done | 27.64% | 54.63% |
| aryehcarmi | SNIS | 101 | done | 21.09% | 43.75% | done | 26.42% | 55.28% |
| aryehcarmi | SNIS | 102 | done | 25.88% | 48.44% | done | 30.93% | 56.59% |
| aryehcarmi | SNIS | 103 | done | 22.36% | 43.75% | done | 30.54% | 54.63% |
| aryehcarmi | SNIS | 104 | done | 21.09% | 42.19% | done | 25.71% | 53.87% |
| aryehcarmi | SNIS | 105 | done | 21.68% | 41.41% | done | 28.17% | 56.61% |

**Seed 103 provenance.** Fresh's training configuration and launch record both specify seed 103. Its starting pass@1 was 95/1,024, compared with 77/1,024 for Count, SNIS and Uncorrected on seed 103. SNIS seed 105 also scored 95/1,024. The Fresh-103 worker recorded an NVIDIA A10G, while the other seed-103 workers recorded an A10. Different seeds can yield the same aggregate count. The records leave the cause of this baseline difference unresolved. All prespecified seeds are included. [Step-0 token comparison](step0-token-check.md)

## Screening and tuning • validation only

All three Fresh screening runs used seed 17. At the winning screening rate of 3e-6, mean pass@1 at steps 16 and 32 was 18.70%, up 10.30 points from baseline. All six screening-to-tuning pass@1 comparisons matched exactly at their recorded rates and steps. They used the same seed.

All 20 latest tuning trials were selectable. The selection score averaged validation pass@1 at steps 64, 80 and 96. Fresh's selected score exceeded the prespecified 10.40% gate. Count at 3e-6 had the weakest tuning score (2.70%) and finished with 4.10% pass@1 at step 96.

| Method | Selected learning rate | Selected tuning score |
| --- | --- | --- |
| Fresh | 9e-06 | 34.90% |
| Uncorrected | 9e-06 | 16.67% |
| Count | 1e-06 | 19.99% |
| SNIS | 9e-06 | 20.64% |

One earlier tuning attempt for Uncorrected at 3e-7 was preempted. Its replacement completed from the start. The CSV uses the latest attempts. Across the 55 latest matrix attempts, all finished with zero recorded numerical failures. The main-run audit reports concentration of the saved importance weights by method, cycle and sampler lag. [Saved-weight audit](weight-audit.md)

## Separate replication • Li et al. step-40 accuracy

The published trainer uses capped token-level importance sampling. Its two arms differ in score centering. Each checkpoint was evaluated on 64 held-out puzzles with eight samples each and evaluation seed 0. The independent initial-model check yielded 42/512 correct completions (8.20%). It is included once in the CSV.

| Training seed | Capped IS | Capped IS + score centering | Paired gain (pp) |
| --- | --- | --- | --- |
| 0 | 140/512 (27.34%) | 167/512 (32.62%) | +5.27 |
| 1 | 112/512 (21.88%) | 168/512 (32.81%) | +10.94 |
| 2 | 92/512 (17.97%) | 150/512 (29.30%) | +11.33 |

Mean accuracy was **22.40%** for capped IS (published 20.9%) and **31.58%** with score centering (published 32.0%). Both means met the ±5.5-point criterion fixed before training. The gain averaged **9.18 points** over three training seeds, with a paired 95% t interval of **+0.76 to +17.60 points**. Agreement was assessed on the means. For example, our capped-IS seed 0 was 10.35 points above its published counterpart. The controlled matrix tests a different change to the training update. [Replication protocol](../../docs/li-training.md) · [Results and source records](../replication/README.md)

**Exploratory observation.** Mean truncation fell from 70.18% to 51.95% with score centering. The fraction containing an answer tag rose from 30.08% to 48.37%. Both changes occurred on each of the three matched seeds. The aggregate evaluator records leave open how much of the accuracy gain came from reaching an answer within the token limit.

## Mechanism evidence

The mechanism study compared final-RMSNorm batch updates at the untrained checkpoint under no drift and induced drift. The assigned correction multiplied each puzzle's Count update by its own estimated multiplier. The shuffled control permuted those multipliers across puzzles. All seven prespecified predictions held on confirmation. Under induced drift, the raw batch-error differences were +0.2303217 for Count minus assigned and +0.1439338 for shuffled minus assigned. After applying the discovery scale for each method, both paired 95% intervals included zero. Under no drift, both scaled intervals also included zero. [Multiplier derivation](../../docs/multiplier-derivation.md) · [Study protocol](../../docs/mechanism-study.md) · [Confirmation estimates and intervals](../poster/numbers.md#approved-confirmation-predictions)

On the eight registered induced-drift confirmation batches, Count and assigned had 5.078142 and 2.645456 times Uncorrected's raw batch error across all parameters. On all 64 confirmation batches, the corresponding ratios were 5.610597 and 2.986059. [Registered full-model check](../mechanism/full-model/confirmation/README.md) · [Full-model extension](../mechanism/full-model/extension/confirmation/README.md)

## Provenance and CSV conventions

Matrix collection used the repository's local collect-only entrypoint sequentially on each owning workspace, followed by local comparison of the final test responses. The counts below are distinct completed trials. [Matrix protocol](../../docs/matrix.md)

| Workspace | Collection completed (UTC) | Screen | Tune | Main | Test |
| --- | --- | --- | --- | --- | --- |
| acarmi | 2026-11-30T15:11:23+00:00 | 3 | 10 | 6 | 6 |
| aryehcarmi | 2026-11-30T15:13:28+00:00 | 0 | 10 | 10 | 10 |

- Matrix main and test used commit `997314d180b24fc12c14236e2107175162cb3510`. Three screening trials used `0807685c42de1ce4146744e4f237c6bec04188b1`, 16 tuning trials used `8f790ec207578a13dffa0eaa422cdafffe02d090` and four tuning trials used the main commit. The original frozen settings have SHA-256 `10a11a6799bc42fceebfc80d412b9e1ec9ee0d5c003d1158746ed79aa4f6a2ab`.
- Replication records come from commit `c96e2e7aa57fe37cbb3c5b770f63e6b1779ce8be`. The replication implementation used `3417041ecbc06c763855d4100bca29fc523252e1`. Commit `028fa25a45237cfba2e845974ccdfb3abf5aeea8` recorded the retention assignment before mechanism-study collection.
- `metrics.csv` contains **316 observed rows**. The 309 controlled-matrix rows comprise 9 screening, 140 tuning, 144 main-validation, and 16 final-test measurements. The seven Li rows comprise one initial-model evaluation and six trained-checkpoint evaluations. Nonapplicable cross-experiment fields are blank. The untrained Li checkpoint has no training seed or learning rate, and its worker record omits the local launch commit.
- Matrix pass@1 is the fraction of all sampled responses that are correct (1,024 responses per validation row and 4,096 per test row). Validation pass@8 counts puzzles solved at least once out of 128. Test pass@8 averages the chance that an eight-response subset contains a success across 256 puzzles. Its exact numerator and denominator count qualifying and total eight-response subsets across puzzles. The denominator is 256 × C(16,8) = 3,294,720. These overlapping subsets are used only to calculate the point estimate.
- Li's per-completion accuracy and correct/total counts are in `li_completion_accuracy_fraction`, `li_correct_completions`, and `li_total_completions`. Each row links to its source. Published reference fields are benchmarks. In both experiments fractions use a 0–1 scale, and `seed` denotes the training seed.
- The SHA-256 digest of the CSV is `71478514979f1781424eb8825334bcce60c15a792673dc45fa80e81c2e4efbee`.
