# Full-model check on the confirmation panel

all 64 batches, extension of the registered check

For this panel, worker 0 used NVIDIA A10G for 16 batches, worker 1 used NVIDIA A10G for 16 batches, worker 2 used NVIDIA A10G for 16 batches, worker 3 used NVIDIA A10G for 16 batches. [GPU records and batch assignments](compute.json)

Column 2 uses induced drift at the pinned, untrained Qwen3-0.6B checkpoint. All candidate batches from 0 through 63 enter the comparison. The reference averages the 64 unmasked reference groups. Its halves are the even and odd reference batches. Each batch uses eight consecutive draws from each of 32 puzzles. [Registered check](../../../predictions.md) · [Study protocol](../../../../../docs/mechanism-study.md)

Raw error is the mean squared Euclidean distance to the reference across candidate batches. Scaled error applies the method’s scalar fitted to final-RMSNorm gradients on discovery. The shuffled control carries each of 20 fixed permutations across all batches, computes its error or cosine, then averages these 20 values. [Frozen scales and difficulty ratio](../../../discovery/frozen.json)

All parameters includes each distinct tensor once, including the shared embedding and output weights. Attention includes its projections and query/key normalization gains. MLP includes the feedforward projections. The final RMSNorm column uses its gain alone. Brackets give 95% percentile intervals from 1,000 paired resamples of the candidate batches (seed `1219171469318050347`). Each resample holds the reference, puzzle panel, multipliers and scalars fixed. The reference split-half cosine is constant under this resampling. [Full precision and per-batch checks](summary.json)

The largest norm-scaled RMSNorm error was **1.12474e-06** across 35,904 unordered pairs, including self-products (limit 0.001). It occurred in batch 29 for `20-22-37=39` and `20-22-37=39`. Each difference is scaled by the product of the two archived vector norms. A zero product requires exact agreement. [Tiny-model direct-gradient check](../../../../../tests/test_full_model_vectors.py) · [Compute receipt](compute.json)

### Raw batch error

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.4930547 [0.3755426, 0.6442203] | 244681.6 [207089.9, 280531] | 105112.1 [88745.54, 120571.9] | 126219.7 [106939.9, 144573.3] |
| SNIS | 0.08436521 [0.06851217, 0.1039852] | 43610.62 [39588.26, 47773.24] | 18733.3 [16991.33, 20497.92] | 22502.16 [20460, 24655.43] |
| Uncorrected | 0.08436521 [0.06851217, 0.1039852] | 43610.62 [39588.26, 47773.24] | 18733.3 [16991.33, 20497.92] | 22502.16 [20460, 24655.43] |
| Count × estimated multiplier | 0.262733 [0.2044123, 0.3380045] | 130223.9 [109752.1, 150180.9] | 56010.94 [47159.09, 64606.24] | 67018.13 [56778.2, 77192.08] |
| Shuffled multipliers | 0.4066667 [0.3108178, 0.5257158] | 203138 [172284.2, 232352.6] | 87221.86 [73794.56, 99763.51] | 104815.4 [88907.56, 119947.8] |
| Difficulty only | 0.3964059 [0.3019861, 0.5170565] | 195757.1 [164762.9, 225569.1] | 84120.89 [70731.8, 97057.84] | 100895 [84904.43, 116327.5] |
| Known t (benchmark) | 0.2566428 [0.2002235, 0.3279194] | 126925 [108265.3, 145427.1] | 54587.44 [46411.8, 62678.81] | 65322.37 [55834.71, 74937.3] |

### Batch error with the frozen scalar

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.00557184 [0.005464067, 0.005695012] | 8472.363 [8367.063, 8579.001] | 3771.075 [3720.477, 3819.814] | 4441.469 [4385.891, 4497.519] |
| SNIS | 0.005550575 [0.005416839, 0.005705515] | 8338.389 [8232.423, 8454.355] | 3711.329 [3662.169, 3764.762] | 4370.541 [4314.476, 4431.893] |
| Uncorrected | 0.005550575 [0.005416839, 0.005705515] | 8338.389 [8232.423, 8454.355] | 3711.329 [3662.169, 3764.762] | 4370.541 [4314.476, 4431.893] |
| Count × estimated multiplier | 0.005579532 [0.005460838, 0.0057237] | 8400.021 [8294.406, 8506.304] | 3737.653 [3688.85, 3786.867] | 4403.338 [4347.755, 4460.578] |
| Shuffled multipliers | 0.005573357 [0.005465689, 0.005694464] | 8470.872 [8368.255, 8575.191] | 3770.458 [3721.952, 3818.581] | 4440.561 [4386.226, 4495.537] |
| Difficulty only | 0.005580742 [0.005471234, 0.005704902] | 8476.628 [8370.07, 8583.449] | 3772.715 [3723.328, 3821.666] | 4443.691 [4387.381, 4500.985] |
| Known t (benchmark) | 0.005580726 [0.005453378, 0.005733196] | 8381.835 [8272.542, 8494.197] | 3729.44 [3679.338, 3782.059] | 4393.715 [4335.649, 4453.614] |

### Raw batch error divided by Uncorrected’s

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 5.844289 [4.901924, 6.799398] | 5.610597 [5.014179, 6.13603] | 5.610978 [5.004834, 6.142955] | 5.609228 [5.002634, 6.143658] |
| SNIS | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] |
| Uncorrected | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] |
| Count × estimated multiplier | 3.114233 [2.671551, 3.604497] | 2.986059 [2.686863, 3.240511] | 2.989914 [2.689445, 3.246105] | 2.978298 [2.68563, 3.229287] |
| Shuffled multipliers | 4.820313 [4.067564, 5.600596] | 4.657995 [4.182817, 5.074611] | 4.65598 [4.175878, 5.071707] | 4.658016 [4.176404, 5.086465] |
| Difficulty only | 4.698689 [3.910481, 5.525288] | 4.488748 [3.969169, 4.945043] | 4.490448 [3.968009, 4.951906] | 4.483791 [3.954878, 4.932807] |
| Known t (benchmark) | 3.042046 [2.633196, 3.475431] | 2.910415 [2.632544, 3.150277] | 2.913926 [2.641931, 3.15728] | 2.902938 [2.631714, 3.139799] |

### Cosine between the mean batch update and the reference

We report point estimates because resampling batches adds noise to the mean update and tends to lower its cosine with the fixed reference.

| Method | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | 0.7822734 | 0.8800104 | 0.8880179 | 0.8809154 |
| SNIS | 0.8174242 | 0.8963344 | 0.9022223 | 0.8973592 |
| Uncorrected | 0.8174242 | 0.8963344 | 0.9022223 | 0.8973592 |
| Count × estimated multiplier | 0.7909733 | 0.8810606 | 0.8882359 | 0.8822771 |
| Shuffled multipliers | 0.7780987 | 0.8768298 | 0.8848041 | 0.8777067 |
| Difficulty only | 0.7725009 | 0.8756688 | 0.8838255 | 0.8767498 |
| Known t (benchmark) | 0.7963033 | 0.8848367 | 0.8917359 | 0.8861198 |

### Reference split-half cosine

| Comparison | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Even vs odd groups | 0.7265969 | 0.8156076 | 0.816962 | 0.819522 |

### scale refit on each parameter set, exploratory

Each method cell gives its scale fitted on the 64 discovery batches, followed by its scaled batch error on confirmation and the 95% interval. The discovery batch squared norms and inner products with the reference determine the nonnegative least-squares fit in `maxrl.mechanism.fit_scalar`. The paired differences subtract errors within the same confirmation batch. All intervals use the same 1,000 paired candidate-batch resamples with the fitted scales and reference held fixed. The shuffled method uses one scale across all 20 permutations. [Discovery scales](../discovery/refit-scales.json) · [Confirmation estimates](refit-summary.json)

| Method or paired difference | Final RMSNorm gain | All parameters | Attention | MLP |
|---|---:|---:|---:|---:|
| Count | s = 0.0196175<br>0.00557184 [0.005464067, 0.005695012] | s = 0.0501723<br>8270.228 [8031.684, 8515.724] | s = 0.0519308<br>3668.323 [3555.033, 3784.037] | s = 0.0508014<br>4332.978 [4205.339, 4465.156] |
| SNIS | s = 0.0528825<br>0.005550575 [0.005416839, 0.005705515] | s = 0.150111<br>8068.955 [7808.442, 8347.792] | s = 0.155793<br>3576.891 [3453.412, 3709.825] | s = 0.15158<br>4224.269 [4084.582, 4373.621] |
| Uncorrected | s = 0.0528825<br>0.005550575 [0.005416839, 0.005705515] | s = 0.150111<br>8068.955 [7808.442, 8347.792] | s = 0.155793<br>3576.891 [3453.412, 3709.825] | s = 0.15158<br>4224.269 [4084.582, 4373.621] |
| Count × estimated multiplier | s = 0.0298725<br>0.005579532 [0.005460838, 0.0057237] | s = 0.0819552<br>8201.917 [7949.8, 8462.325] | s = 0.0848734<br>3634.854 [3516.157, 3755.181] | s = 0.0830165<br>4295.828 [4161.234, 4436.121] |
| Shuffled multipliers | s = 0.0215811<br>0.005573357 [0.005465689, 0.005694464] | s = 0.0555083<br>8269.76 [8038.355, 8506.713] | s = 0.0574719<br>3668.176 [3557.292, 3780.33] | s = 0.0561918<br>4332.464 [4208.871, 4460.496] |
| Difficulty only | s = 0.0224019<br>0.005580742 [0.005471234, 0.005704902] | s = 0.0585193<br>8301.633 [8056.038, 8553.298] | s = 0.0605533<br>3682.23 [3565.43, 3801.013] | s = 0.0593121<br>4349.546 [4218.461, 4485.533] |
| Known t (benchmark) | s = 0.031437<br>0.005580726 [0.005453378, 0.005733196] | s = 0.0870138<br>8204.082 [7941.156, 8468.679] | s = 0.0900742<br>3635.919 [3511.708, 3760.667] | s = 0.0881073<br>4296.728 [4156.843, 4440.091] |
| Count minus assigned | -7.692008e-06 [-4.42874e-05, +2.344259e-05] | +68.31122 [-4.616721, +139.8047] | +33.46872 [-0.528077, +67.28064] | +37.15033 [-2.008939, +76.26643] |
| Shuffled minus assigned | -6.174826e-06 [-4.261581e-05, +2.546133e-05] | +67.8423 [-7.179158, +141.3544] | +33.32202 [-1.988007, +67.6326] | +36.63645 [-3.53774, +76.89488] |
| Count minus Uncorrected | +2.126472e-05 [-4.811593e-05, +8.574772e-05] | +201.2738 [+65.14473, +339.6202] | +91.43159 [+27.49572, +156.7554] | +108.7094 [+37.07457, +183.5118] |
| Assigned minus Uncorrected | +2.895673e-05 [-2.224918e-05, +8.147451e-05] | +132.9626 [+32.14337, +238.3714] | +57.96287 [+10.82102, +108.1801] | +71.55909 [+18.81354, +127.2331] |

The two comparisons with Uncorrected were added after the first version of this table was read. [Confirmation batch moments](summary.json)

[Poster figure (PDF)](../../../../poster/full-model-extension.pdf) · [300 dpi PNG](../../../../poster/full-model-extension.png)

[Batch scatter and error of the average update](../split/README.md)

[Report and figure generator](../../../../../scripts/report_full_model.py)
