# Full-model check on the discovery panel

Eight registered batches

Column 2 uses induced drift at the pinned, untrained Qwen3-0.6B checkpoint. Candidate batches are groups 0, 9, 18, 27, 36, 45, 54 and 63. The reference averages the same eight unmasked reference groups. Its halves use {0, 18, 36, 54} and {9, 27, 45, 63}. Each batch uses eight consecutive draws from each of 32 puzzles. [Registered check](../../predictions.md) · [Study protocol](../../../../docs/mechanism-study.md)

Raw error is the mean squared Euclidean distance to the reference across candidate batches. Scaled error applies the method’s scalar fitted to final-RMSNorm gradients on discovery. The shuffled control carries each of 20 fixed permutations across all batches, computes its error or cosine, then averages these 20 values. [Frozen scales and difficulty ratio](../../discovery/frozen.json)

All parameters includes each distinct tensor once, including the shared embedding and output weights. Attention includes its projections and query/key normalization gains. MLP includes the feedforward projections. The final RMSNorm column uses its gain alone. The registered eight-batch results are descriptive point estimates. [Full precision and per-batch checks](summary.json)

The largest norm-scaled RMSNorm error was **2.406267e-05** across 4,488 unordered pairs, including self-products (limit 0.001). It occurred in batch 36 for `24-58-89-91=80` and `R`. Each difference is scaled by the product of the two archived vector norms. A zero product requires exact agreement. [Tiny-model direct-gradient check](../../../../tests/test_full_model_vectors.py) · [Compute receipt](compute.json)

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

[Report and figure generator](../../../../scripts/report_full_model.py)
