# Full-model check on the discovery panel

all 64 batches, extension of the registered check

For this panel, worker 0 used NVIDIA A10G for 16 batches, worker 1 used NVIDIA A10G for 16 batches, worker 2 used NVIDIA A10G for 16 batches, worker 3 used NVIDIA A10G for 16 batches. [GPU records and batch assignments](compute.json)

Column 2 uses induced drift at the pinned, untrained Qwen3-0.6B checkpoint. All candidate batches from 0 through 63 enter the comparison. The reference averages the 64 unmasked reference groups. Its halves are the even and odd reference batches. Each batch uses eight consecutive draws from each of 32 puzzles. [Registered check](../../../predictions.md) · [Study protocol](../../../../../docs/mechanism-study.md)

Raw error is the mean squared Euclidean distance to the reference across candidate batches. Scaled error applies the method’s scalar fitted to final-RMSNorm gradients on discovery. The shuffled control carries each of 20 fixed permutations across all batches, computes its error or cosine, then averages these 20 values. [Frozen scales and difficulty ratio](../../../discovery/frozen.json)

All parameters includes each distinct tensor once, including the shared embedding and output weights. Attention includes its projections and query/key normalization gains. MLP includes the feedforward projections. The final RMSNorm column uses its gain alone. Brackets give 95% percentile intervals from 1,000 paired resamples of the candidate batches (seed `5257665036740411567`). Each resample holds the reference, puzzle panel, multipliers and scalars fixed. The reference split-half cosine is constant under this resampling. [Full precision and per-batch checks](summary.json)

The largest norm-scaled RMSNorm error was **1.344145e-06** across 35,904 unordered pairs, including self-products (limit 0.001). It occurred in batch 20 for `8-10-19-37=74` and `8-10-19-37=74`. Each difference is scaled by the product of the two archived vector norms. A zero product requires exact agreement. [Tiny-model direct-gradient check](../../../../../tests/test_full_model_vectors.py) · [Compute receipt](compute.json)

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

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.7759727 [0.5346217, 0.7646037] | 0.8943307 [0.6981684, 0.8797387] | 0.895407 [0.7023029, 0.8839387] | 0.8991926 [0.7048258, 0.8837742] |
| SNIS | 0.8614966 [0.6218283, 0.8267274] | 0.9281013 [0.8210383, 0.9121724] | 0.9297499 [0.8241478, 0.9155709] | 0.9308052 [0.822212, 0.9147242] |
| Uncorrected | 0.8614966 [0.6218283, 0.8267274] | 0.9281013 [0.8210383, 0.9121724] | 0.9297499 [0.8241478, 0.9155709] | 0.9308052 [0.822212, 0.9147242] |
| Count × estimated multiplier | 0.8271549 [0.5855054, 0.7928907] | 0.9183877 [0.7835657, 0.8990694] | 0.9193463 [0.7861097, 0.9023846] | 0.9224637 [0.7885416, 0.9028475] |
| Shuffled multipliers | 0.7760894 [0.5389335, 0.759583] | 0.8926416 [0.6948434, 0.8774065] | 0.893787 [0.6994359, 0.8815405] | 0.8974215 [0.7012488, 0.8813796] |
| Difficulty only | 0.771494 [0.518538, 0.7609238] | 0.8950747 [0.7010738, 0.8768214] | 0.8958204 [0.705831, 0.8808278] | 0.9003046 [0.7085154, 0.8809288] |
| Known t (benchmark) | 0.8387372 [0.5923954, 0.7992156] | 0.9207431 [0.7890385, 0.9010522] | 0.9216504 [0.7919538, 0.9038622] | 0.9246974 [0.7936851, 0.904714] |

### Reference split-half cosine

| Comparison | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Even vs odd groups | 0.4652463 | 0.8837917 | 0.88556 | 0.8878359 |

For the exploratory confirmation table, each parameter set also has seven scales fitted on these discovery batches. [Discovery refit scales and source hash](refit-scales.json)

[Report and figure generator](../../../../../scripts/report_full_model.py)
