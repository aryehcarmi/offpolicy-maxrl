# Full-model check on the confirmation panel

Eight registered batches

Column 2 uses induced drift at the pinned, untrained Qwen3-0.6B checkpoint. Candidate batches are groups 0, 9, 18, 27, 36, 45, 54 and 63. The reference averages the same eight unmasked reference groups. Its halves use {0, 18, 36, 54} and {9, 27, 45, 63}. Each batch uses eight consecutive draws from each of 32 puzzles. [Registered check](../../predictions.md) · [Study protocol](../../../../docs/mechanism-study.md)

Raw error is the mean squared Euclidean distance to the reference across candidate batches. Scaled error applies the method’s scalar fitted to final-RMSNorm gradients on discovery. The shuffled control carries each of 20 fixed permutations across all batches, computes its error or cosine, then averages these 20 values. [Frozen scales and difficulty ratio](../../discovery/frozen.json)

All parameters includes each distinct tensor once, including the shared embedding and output weights. Attention includes its projections and query/key normalization gains. MLP includes the feedforward projections. The final RMSNorm column uses its gain alone. The registered eight-batch results are descriptive point estimates. [Full precision and per-batch checks](summary.json)

The largest norm-scaled RMSNorm error was **1.652591e-05** across 4,488 unordered pairs, including self-products (limit 0.001). It occurred in batch 27 for `6-13-68-92=43` and `6-13-68-92=43`. Each difference is scaled by the product of the two archived vector norms. A zero product requires exact agreement. [Tiny-model direct-gradient check](../../../../tests/test_full_model_vectors.py) · [Compute receipt](compute.json)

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

[Report and figure generator](../../../../scripts/report_full_model.py)
