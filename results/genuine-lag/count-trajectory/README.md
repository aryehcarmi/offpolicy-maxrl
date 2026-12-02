# Count trajectory · discovery screen

**Decision: stop at screening.** The untrained sampler and Count-101 step-64 target passed the drift gate. Five usable puzzles held 160 of the target’s 618 nonempty groups (25.89%, against the required 80%). The 95% interval for the weighted-stale-minus-direct rate also crossed the −3-point boundary. No condition qualified for full collection.

## Gate measurements

| Discovery measurement | Lag 64 |
|---|---:|
| Untrained pass@1, 8,192 saved responses | 12.70% |
| Count-101 step-64 pass@1, 8,192 new responses | 25.88% |
| Split-half drift covariance | 0.079124 |
| Pooled-rate null 95th percentile (2,000 simulations, seed 62312) | 0.004407 |
| Drift gate (also requires covariance > 0.0025) | Pass |
| Sampler puzzles with K = 0 | 7 / 32 |
| Puzzles with ESS ≥ 16 and ESS/K ≥ 0.25 | 5 / 32 |
| Target nonempty groups from usable puzzles | 160 / 618 (25.89%) |
| Weighted stale solve rate | 22.50% |
| Weighted stale − direct target, equal puzzle weights | −3.38 percentage points |
| 95% within-puzzle bootstrap interval (1,000 resamples, seed 62313) | [−6.61, +0.03] percentage points |
| Overlap gate | Fail |
| Mean r(W − 1) | +9.80 percentage points |
| Direct target − sampler | +13.18 percentage points |
| Largest successful weight share, within any puzzle / pooled | 100% / 2.758% |
| Largest all-draw weight share, within any puzzle / pooled | 22.920% / 0.778% |
| Largest absolute self-rescored log weight across the target pool | 0.00036133 |

The per-puzzle table includes all seven zero-success puzzles, and gives the direct and weighted rates and their difference for each of the 32 discovery puzzles. [Per-puzzle gaps and overlap](screen-by-puzzle.csv) · [Full-precision statistics and selection](screen.json) · [Fresh screen results](../fresh-screen/README.md)

## Collection and cost

The [Fresh decision](https://github.com/aryehcarmi/offpolicy-maxrl/commit/68d0289ba1aab42a1f86ba6fc8cd7bb519f5fe9b) preceded fallback sampling. An independent CPU transfer verified all 12 files from the four untrained screening shards byte for byte on the destination Volume. Count-101 at checkpoint `448d078420934eb7ba7adaa2cfd2ef81/step-000064` rescored those same 8,192 saved responses. Each of the four rescored response files matched its original SHA-256. Four additional discovery shards provided 8,192 new responses from the target. The collector and launcher used commit `ff9ea23`. The immutable outputs and corresponding worker receipts are under `genuine-lag/fallback/count/discovery/` and `genuine-lag/receipts/fallback/count/discovery/` on the aryehcarmi `countdown-maxrl` Volume. [Count run](https://modal.com/apps/aryehcarmi/main/ap-eAzmKRRnx3yGMFTsOXjxcK) · [Fixed protocol](../../../docs/genuine-lag.md)

Worker receipts total $2.33 for the fallback and $10.79 for the Fresh screen ($13.12 combined). At 11:27 p.m. Eastern on November 30, the two workspaces had metered $13.32 under the genuine-lag study tag, against the $200 cap. The separate descriptive baseline metered $1.75. The failed fallback ends column 3 before full collection, predictions or the full-model check.
