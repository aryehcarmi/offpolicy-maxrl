# Overnight comparisons on Countdown and sorting

**added Dec 10, exploratory** · December 9–10, 2026

On 256 previously untouched Countdown puzzles, short-lag capped Count improved first-answer accuracy by **3.84 percentage points** over tuned Count (95% paired interval +1.69 to +5.98) and trailed tuned Fresh by **5.57 points** (−8.07 to −3.06). On 256 previously untouched sorting puzzles, the fixed-sampler exact multiplier and Fresh at the same learning rate reached **68.44% and 68.58% pass@8**, respectively. The multiplier's difference from Fresh was −0.14 points (−0.30 to +0.02). [Countdown endpoints](report/final-confirmation-endpoints.csv) · [Paired comparisons](report/final-confirmation-comparisons.csv) · [Sorting checks](report/sorting-confirmations-by-seed.csv)

## Design and selection

The sweep tried 26 training configurations, 15 on sorting and 11 on Countdown. The grid below also shows the optional sorting configuration with zero completed seeds. There were 102 completed seed-level training runs. The [run ledger](runs.csv) covers 213 planned slots, including generation, controls and evaluations. Of these, 193 completed and 20 were skipped. The [attempt ledger](report/attempts.csv) records 214 attempts, including 13 infrastructure failures and eight failures to locate the archived answer bank.

- **Countdown.** From the update-96 checkpoint, each training arm ran 32 updates. Set A reused the answers generated at update 64. Set B used answers sampled at update 96. Each bank's highest mean validation pass@1 over seeds 101–105 determined its original-test entry. The prespecified success criterion was a two-sided 95% paired t interval entirely above zero versus tuned Count. Meeting the original-panel criterion qualified the recent-bank winner for confirmation on previously untouched puzzles. For each seed, the three confirmation arms saw the same 256 previously untouched puzzles with 16 draws per puzzle.
- **Sorting.** Tuning used seed 17. Rates were ranked by mean validation pass@8 at updates 16, 24 and 32, with ties going to the lower rate. Five-seed comparisons used seeds 201–205. The tracking criterion required a pass@8 difference from same-rate Fresh within 10 points in absolute value and an interval above zero versus tuned Count. The separate sorting-skill criterion required a pass@1 gain over Count across all six validation answer relabelings and on the untouched panel. None of the seven configurations checked met that skill criterion.

The [original protocol](protocol.md) records the criteria and original timing. An extension relaxed the training and scoring deadlines. The seed sets, scoring panels and selection rules carried through. Differences reported here use percentage points. Two-sided 95% paired t intervals use the differences for matched training seeds. [Recorded decisions](decisions.json) · [Selection and confirmation outcomes](report/decisions.json)

## Countdown configurations · added Dec 10, exploratory

Entries are mean pass@1 (%). A dash marks an unevaluated panel. Original-test entries are the validation winners for the two banks.

| Answer bank or sampler | Method | Learning rate | Seeds completed | Validation | Original test |
|---|---|---:|---:|---:|---:|
| A, older | SNIS | 3e-6 | 5 | 22.60 | — |
| A, older | SNIS | 9e-6 | 5 | 24.22 | 27.91 |
| A, older | Count, cap 2 | 3e-6 | 5 | 23.75 | — |
| A, older | Count, cap 2 | 9e-6 | 5 | 23.91 | — |
| B, recent | Count | 1e-6 | 5 | 23.79 | — |
| B, recent | Count | 3e-6 | 5 | 20.25 | — |
| B, recent | Count | 9e-6 | 5 | 11.15 | — |
| B, recent | SNIS | 3e-6 | 5 | 23.91 | — |
| B, recent | SNIS | 9e-6 | 5 | 25.33 | — |
| B, recent | Count, cap 2 | 3e-6 | 5 | 25.25 | — |
| B, recent | Count, cap 2 | 9e-6 | 5 | 27.19 | 31.87 |

## Sorting configurations · added Dec 10, exploratory

Entries are mean pass@8 (%). A dash marks an unevaluated panel. Sorting tuning rows use the final tuning validation for the table. Rate selection used the three-update mean specified above.

| Answer bank or sampler | Method | Learning rate | Seeds completed | Validation | Original test |
|---|---|---:|---:|---:|---:|
| Fixed | SNIS | 1e-4 | 5 | 60.27 | 58.53 |
| Fixed | SNIS | 1e-5 | 5 | 59.32 | 58.22 |
| Fixed | Fresh | 3e-6 | 5 | 63.88 | 62.21 |
| Fixed | Exact multiplier | 3e-6 | 5 | 63.74 | 62.10 |
| Tuning, fixed | Fresh | 3e-5 | 1 | 61.65 | — |
| Tuning, fixed | Fresh | 3e-6 | 1 | 63.77 | — |
| Tuning, fixed | Exact multiplier | 1e-4 | 1 | 61.81 | — |
| Tuning, fixed | Exact multiplier | 1e-5 | 1 | 61.32 | — |
| Tuning, fixed | Exact multiplier | 1e-6 | 1 | 63.74 | — |
| Tuning, fixed | Exact multiplier | 3e-5 | 1 | 60.42 | — |
| Tuning, fixed | Exact multiplier | 3e-6 | 1 | 62.13 | — |
| Refresh every 16 | Count | 1e-4 | 5 | 31.27 | 31.27 |
| Refresh every 16 | Exact multiplier | 1e-4 | 5 | 72.74 | 71.33 |
| Refresh every 8 | Exact multiplier | 1e-4 | 0 | — | — |
| Refresh every 16 | Exact multiplier | 1e-5 | 5 | 64.06 | 62.28 |
| Refresh every 16 | SNIS | 1e-4 | 5 | 70.60 | 69.13 |

## Reading the reported comparisons

On Countdown the Set B winner capped whole-response importance ratios at 2. It beat tuned Count on the original test by **3.65 pass@1 points** (+1.67 to +5.63), and by **3.84** on the untouched panel. Its learning rate (9e-6) and sampler age also differed from tuned Count. The validation comparison that held the response bank and learning rate fixed was **27.19% capped versus 11.15% uncapped**. Short-lag SNIS at that same rate reached 25.33% on validation. On older answers no rule demonstrated a held-out gain over Count. Only the validation winner, SNIS at 9e-6, advanced to the original test and its paired difference was −0.31 points (−1.24 to +0.62). [All configurations, seeds and intervals](report/configurations.json)

On sorting the fixed exact multiplier at 3e-6 tracked same-rate Fresh on untouched pass@8. High-rate SNIS at 1e-4 improved original-test pass@8 versus frozen tuned Count by **26.09 points** with the sampler fixed and by **36.69 points** with refresh every 16 updates. The relabeling checks limit what those gains establish about sorting by numerical value. [By-update validation](report/sorting-validation-by-update.csv) · [Fixed-sampler tests](report/priority-1.csv) · [Refresh comparisons](report/priority-4.csv)

## Rows used in the executive summary

Figure 2 matches the shared report. The experiments text and Table 2 references below follow the December 10 local overnight paper draft. In the shared version used to verify Figure 2, Table 2 gives hours by stage.

- **Figure 2a, sorting validation.** The open symbols show runs at 1e-6 and the filled symbols show runs at 1e-4. Tuned Fresh and all four low-rate curves use the [frozen validation exports](../lag-window/validation-curves.csv). The high-rate Count, SNIS and exact multiplier curves use the [December 10 periodic runs](report/sorting-validation-by-update.csv), with a sampler refresh every 16 updates. Their update-64 means were 31.3%, 70.6% and 72.7% pass@8, respectively. Low-rate Fresh uses three seeds. Each other curve uses five. The low-rate exact multiplier matches Count’s step length with a fixed sampler. The high-rate exact multiplier takes its own step length, so their comparison varies more than the learning rate.
- **Figure 2b, held-out test.** The table compares each puzzle’s own multiplier with a shuffled assignment across five paired seeds. On sorting, the exact multiplier gained 26.9 pass@8 points (95% paired interval +24.7 to +29.2). On Countdown, the estimated multiplier differed by −0.2 points (−0.9 to +0.4). These rows use the [frozen test endpoints](../lag-window/test-endpoints.csv) and [paired test comparisons](../lag-window/paired-test-comparisons.csv). [Figure 2 PDF](figure/figure-2.pdf)
- **Sorting follow-up in the experiments section.** The untouched-panel comparison uses fixed-sampler `Oracle-own` and Fresh at 3e-6, with the frozen tuned Count control. The original-test comparisons for the refreshed methods use the periodic training configurations above. [Untouched rows](report/sorting-confirmations-by-seed.csv) · [Refreshed runs](report/priority-4.csv)
- **Table 2 and the Countdown follow-up.** The three recent-bank rows are Set B Count, SNIS and capped Count at 9e-6. Validation scores come from the [bank comparisons](report/priority-5.csv). Tuned Count and Fresh are the [frozen controls](../lag-window/test-endpoints.csv). The original test used the selected cap and the frozen controls. The [15 untouched-panel endpoints](report/final-confirmation-endpoints.csv) supply all three methods on that panel.

## Data and reproduction

The per-run exports retain the evaluator's scores and checkpoint identifiers. The final Countdown tables cover all 15 method–seed pairs. Each row of [confirmation draw outcomes](report/confirmation-draw-outcomes.csv) gives 16 correctness bits in draw order for one seed, method and puzzle. These 61,440 draws reproduce the official per-puzzle pass@1 and pass@8.

From the repository root, run `python tools/dec10_overnight/readout.py --out rebuilt-dec10`. The following tables rebuild byte-for-byte from the committed evidence:

- `priority-1.csv` through `priority-5.csv`, `seed-level-endpoints.csv` and `attempts.csv`
- `sorting-validation-by-update.csv` and `sorting-confirmations-by-seed.csv`
- `final-confirmation-endpoints.csv`, `final-confirmation-comparisons.csv` and `countdown-confirmation-by-seed.csv`

The same command also rebuilds the report's [configuration details](report/configurations.json) and [selection decisions](report/decisions.json). The [run ledger](runs.csv), [export coverage inventory](report/raw-export-coverage.csv), and [compact draw outcomes](report/confirmation-draw-outcomes.csv) are published as built. The ledger and inventory record operational events. Recreating the individual draw bits requires the external token-level responses. The rebuild checks every compact draw row against the published per-puzzle scores.

The [published evidence checksums](RESULTS.sha256) cover 1,556 included files. From this folder, run `shasum -a 256 -c RESULTS.sha256`. Token-level responses are kept outside the repository. Three lists identify their original bytes by relative path: [160 archived Set A batches](ARCHIVED-SET-A-INPUTS.sha256), [1,492 candidate and evaluation files in the earlier raw export](RAW-SHA256SUMS.txt), and [480 final confirmation shards](report/confirmation-raw-draws.sha256). Thirty-two final shards also occur in the earlier export, giving 2,100 distinct external paths.
