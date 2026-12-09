# eight-probe split-half repeatability

Countdown M-match, restricted to puzzle groups with at least one successful candidate.

| Seed | Eligible groups | Multiplier < 0.8 | Multiplier > 1.25 | Either tail | Both probe pools zero | Within-update log correlation | Covariance / full log variance |
|---|---:|---:|---:|---:|---:|---:|---:|
| 101 | 531 | 42.94% | 8.10% | 51.04% | 2.45% | -0.0468 | -0.1174 |
| 102 | 513 | 40.55% | 8.58% | 49.12% | 1.75% | -0.0221 | -0.0601 |
| 103 | 522 | 33.14% | 12.45% | 45.59% | 2.11% | 0.0904 | 0.1373 |
| 104 | 501 | 42.12% | 7.98% | 50.10% | 1.80% | -0.0566 | -0.1151 |
| 105 | 500 | 43.80% | 12.00% | 55.80% | 2.20% | 0.0492 | 0.0695 |
| Pooled | 2567 | 40.48% | 9.82% | 50.29% | 2.06% | 0.0028 | -0.0080 |

Shares use puzzle groups with at least one success among eight training candidates. Split each 16-probe pool independently into complementary halves of eight, conditional on its observed successes. Recompute log[a(current)/a(old)] with a(p)=sum((1-p)^j, j=0..7). Average Pearson correlations within updates, then across 200 random splits. Divide the mean within-update sample covariance across updates and splits by the mean within-update sample variance of the saved full-probe log multiplier. Each eligible update has equal weight. Splits are Monte Carlo draws, not independent study replicates.
