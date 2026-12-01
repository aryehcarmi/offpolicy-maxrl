# Fresh trajectory · discovery screen

**Selected lag: none.** Lags 1 and 4 passed overlap, but their split-half drift covariances were below the thresholds. Lag 16 failed both gates. At lag 64, the covariance was 0.32617, while zero puzzles met the overlap criteria. The prespecified next condition is **Count trajectory**, seed 101, target step 64, using the saved untrained responses.

## Gate measurements

Each row uses 32 discovery puzzles and 256 draws per puzzle from each checkpoint. The target is Fresh-101 at step 64. Coverage counts the target’s nonempty groups belonging to usable puzzles. Gaps and intervals are in percentage points of pass@1. The drift threshold was the larger of 0.0025 and the simulated 95th percentile. Overlap required at least 80% coverage and a 95% interval within ±3 points. [Fixed protocol](../../../docs/genuine-lag.md)

| Lag | Sampler pass@1 | Target pass@1 | Drift covariance | Null 95th | Drift | K = 0 puzzles | Usable puzzles | Covered groups | Coverage | Weighted stale − target (95% interval) | Overlap |
|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|:---:|
| 1 | 49.29% | 49.18% | -0.001932 | 0.002325 | Fail | 7 | 23 | 694/700 | 99.14% | -0.37 [-1.43, +0.71] | Pass |
| 4 | 49.00% | 49.18% | -0.000362 | 0.002447 | Fail | 5 | 21 | 665/700 | 95.00% | -0.01 [-1.64, +1.70] | Pass |
| 16 | 46.63% | 49.18% | -0.001489 | 0.002249 | Fail | 6 | 0 | 0/700 | 0.00% | -4.18 [-8.03, +0.15] | Fail |
| 64 | 12.70% | 49.18% | 0.326171 | 0.003773 | Pass | 7 | 0 | 0/700 | 0.00% | -49.05 [-49.75, -48.35] | Fail |

## Weight concentration and change in solve rate

The first two shares use successful draws (rW). The next two use all draws (W). The within-puzzle column gives the largest share in any puzzle, and the pooled column uses a single denominator over the entire lag pool. A puzzle with only one success gives that success 100% of its successful weight. The last two columns give percentage-point changes.

| Lag | Largest successful share within puzzle | Largest successful share pooled | Largest all-draw share within puzzle | Largest all-draw share pooled | Mean r(W − 1) | Direct target − sampler |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100.00% | 0.090% | 3.17% | 0.099% | -0.485 | -0.110 |
| 4 | 100.00% | 0.322% | 6.19% | 0.193% | +0.177 | +0.183 |
| 16 | 100.00% | 1.586% | 37.80% | 1.615% | -1.628 | +2.551 |
| 64 | 100.00% | 73.750% | 99.79% | 35.035% | -12.560 | +36.487 |

The per-puzzle table gives all 128 stale-pool comparisons, including puzzles with zero successes, with ESS, ESS/K, largest shares, direct and weighted rates and their gaps. [Per-puzzle table](screen-by-puzzle.csv) · [Selection and full-precision gate results](screen.json)

## Collection and cost

The 20 immutable eight-puzzle shards contain 40,960 draws. The largest absolute self-rescored log weight across all 8,192 step-64 draws was 0.0003046042 (limit 0.01). The pilot ran 1,496.14 worker-seconds and cost an estimated $0.55. Its whole-column projection was $44.68, including the possible fallback, full collection, vector scores and deferred full-model check. The 20 Fresh screen worker receipts totaled $10.79. Modal had metered $10.94 for column 3 at screen completion; billing can lag. The descriptive test baseline is accounted separately.

Records are under `genuine-lag/screen/fresh/discovery/step-<step>/screen/chunk-<0..3>/` on the acarmi `countdown-maxrl` Volume, with a matching path under `genuine-lag/receipts/` for worker timing and cost. All 20 score archives matched their shard SHA-256 inventories. Collector commit `670e73cb3561a8c3d3fe14b34e7d783fa1116bf8`. Target checkpoint `e8cbee04b8374a78932eb5597297b7fb/step-000064`. [Preregistered protocol](../../../docs/genuine-lag.md) · [Screen analysis](../../../src/maxrl/genuine_lag_screen.py)
