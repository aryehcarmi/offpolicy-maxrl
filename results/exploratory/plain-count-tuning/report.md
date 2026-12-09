# Exploratory Count tuning

| Learning rate | State | Updates measured | pass@1 at 64 | pass@1 at 80 | pass@1 at 96 | Mean pass@1 | Largest successful weight |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1.5e-06 | failed | 0 / 96 | — | — | — | — | — |
| 2e-06 | failed | 0 / 96 | — | — | — | — | — |

Both attempts ended with a write permission error at the baseline validation export, before the first update. Neither produced a measured step length, successful weight or validation endpoint.
