# Capped Count tuning

added Dec 7, exploratory

| Rate | Status | Attempt | Measured updates | pass@1 at 64 | pass@1 at 80 | pass@1 at 96 | Mean pass@1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 9e-06 | complete | 1 | 96/96 | 18.750% | 25.586% | 24.609% | 22.982% |
| 3e-06 | complete | 1 | 96/96 | 16.113% | 19.141% | 24.609% | 19.954% |

Both runs use tuning seed 17 and cap each successful response’s raw importance weight at 2.
The score is the mean validation pass@1 at updates 64, 80 and 96.

[Per-update step lengths and weight statistics](per-update.csv)

The requested SGD step length equals learning rate times gradient norm. The realized length is the measured L2 distance between FP32 parameters before and after the update. Weight statistics pool the successful candidate responses in that update. Raw weights are exp(current minus sampling full-response log probability). Used weights are individually capped before computing each summary. Each ESS is (sum of weights)² divided by the sum of squared weights for its own pool. The log columns retain values beyond the representable weight range. Zero successes give zero ESS and blank distribution statistics.
