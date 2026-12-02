# Batch scatter and error of the average update

This descriptive analysis was added on 2 December 2026, after the results had been read. It splits the induced-drift extension's squared batch error over all 64 candidate batches on each panel. The tables cover all parameters and the final RMSNorm gain. The CSV also includes attention and MLP. [All parameter sets and full-precision values](split.csv)

## How the split was calculated

For each method, let $g_b$ be candidate batch $b$'s update, $R$ the mean of the 64 fresh reference batches and $R^2=\|R\|^2$. The saved batch moments are $n_b=\|g_b\|^2$ and $d_b=\langle g_b,R\rangle$. Write $N=\operatorname{mean}_b n_b$, $D=\operatorname{mean}_b d_b$ and $\bar g=\operatorname{mean}_b g_b$. The extension computes $c$ (its `cosine_of_mean`) as the cosine of $\bar g$ with $R$, using equal weights across all 64 candidate batches. [Cosine and bootstrap implementation](../../../../../src/maxrl/full_model_bootstrap.py)

The squared length of the average update is $G^2=\|\bar g\|^2=(D/(c\sqrt{R^2}))^2$. At the raw scale, batch error is $N-2D+R^2$, error of the average update is $G^2-2D+R^2$, and scatter is $N-G^2$. Scatter plus error of the average update equals batch error.

At a saved discovery refit scale $s$, batch error is $s^2N-2sD+R^2$, error of the average update is $s^2G^2-2sD+R^2$, and scatter is $s^2(N-G^2)$. Scatter share divides scatter by batch error. The mean length ratio is $\sqrt{G^2/R^2}$ at the raw scale and $s\sqrt{G^2/R^2}$ at the positive refit scales. Shuffled's saved moments average over permutations, so only its raw batch error is reported. [Discovery moments](../discovery/summary.json) · [Confirmation moments](../confirmation/summary.json) · [Discovery refit scales](../discovery/refit-scales.json) · [Confirmation refit errors](../confirmation/refit-summary.json)

The error split has no intervals. Recomputing the squared length of a resampled mean would require inner products between batches, which the published summaries did not save. The reference estimates the Fresh update from 64 fresh batches. Error of the average update includes sampling noise from both averages. In expectation, this gives an upper bound on the systematic part of the error. The scatter share is correspondingly a lower-bound estimate of the noise share.

Per-batch alignment is $a_b=d_b/\sqrt{n_b R^2}$. Its mean and the paired differences use the extension's 1,000 resamples of the 64 candidate batches with replacement, using the original seed for each panel and the same batch indices across methods. The 95% percentile intervals are conditional on the reference and the multipliers. Positive scaling leaves both cosines unchanged, so each is shown once. We describe lower scatter without a resolved gain in alignment as reducing noise. When the paired alignment interval includes zero, direction is “not resolved”.

## Discovery

### All parameters

| Method | Scale | Batch error | Error of average update | Scatter | Scatter share | Mean length ratio |
|---|---:|---:|---:|---:|---:|---:|
| Count | raw | 344013.6 | 5907.362 | 338106.2 | 98.28% | 1.318788 |
| Count | 0.05017227 | 14612.84 | 13761.74 | 851.1 | 5.82% | 0.06616658 |
| SNIS | raw | 65017.93 | 2723.956 | 62293.98 | 95.81% | 0.7363988 |
| SNIS | 0.1501109 | 13938.46 | 12534.77 | 1403.687 | 10.07% | 0.1105415 |
| Uncorrected | raw | 65017.93 | 2723.956 | 62293.98 | 95.81% | 0.7363988 |
| Uncorrected | 0.1501109 | 13938.46 | 12534.77 | 1403.687 | 10.07% | 0.1105415 |
| Assigned | raw | 170995.4 | 2780.88 | 168214.5 | 98.37% | 1.068317 |
| Assigned | 0.08195518 | 14283.03 | 13153.2 | 1129.838 | 7.91% | 0.08755412 |
| Shuffled | raw | 278068.2 | — | — | — | — |
| Difficulty only | raw | 248509.3 | 3810.353 | 244699 | 98.47% | 1.110673 |
| Difficulty only | 0.05851928 | 14628.35 | 13790.37 | 837.9733 | 5.73% | 0.06499579 |
| Known t (benchmark) | raw | 155467.2 | 2552.681 | 152914.5 | 98.36% | 1.030826 |
| Known t (benchmark) | 0.08701376 | 14249.2 | 13091.42 | 1157.776 | 8.13% | 0.08969607 |

| Method or paired difference | Cosine of average update | Mean batch alignment | 95% interval |
|---|---:|---:|---:|
| Count | 0.894331 | 0.244204 | [0.184202, 0.304291] |
| SNIS | 0.928101 | 0.310716 | [0.256978, 0.364088] |
| Uncorrected | 0.928101 | 0.310716 | [0.256978, 0.364088] |
| Assigned | 0.918388 | 0.287467 | [0.228889, 0.344654] |
| Difficulty only | 0.895075 | 0.244732 | [0.184937, 0.304045] |
| Known t (benchmark) | 0.920743 | 0.291292 | [0.231683, 0.349208] |
| Assigned minus Count | — | 0.043263 | [0.026105, 0.061025] |
| Assigned minus Uncorrected | — | -0.023250 | [-0.043188, -0.003572] |

### Final RMSNorm gain

| Method | Scale | Batch error | Error of average update | Scatter | Scatter share | Mean length ratio |
|---|---:|---:|---:|---:|---:|---:|
| Count | raw | 0.5420657 | 0.009162206 | 0.5329034 | 98.31% | 1.566855 |
| Count | 0.01961754 | 0.008739504 | 0.008534417 | 0.0002050867 | 2.35% | 0.03073784 |
| SNIS | raw | 0.109063 | 0.002387307 | 0.1066757 | 97.81% | 0.7675618 |
| SNIS | 0.05288253 | 0.008639973 | 0.008341648 | 0.0002983252 | 3.45% | 0.04059061 |
| Uncorrected | raw | 0.109063 | 0.002387307 | 0.1066757 | 97.81% | 0.7675618 |
| Uncorrected | 0.05288253 | 0.008639973 | 0.008341648 | 0.0002983252 | 3.45% | 0.04059061 |
| Assigned | raw | 0.2744032 | 0.003697097 | 0.2707061 | 98.65% | 1.138808 |
| Assigned | 0.02987248 | 0.00870112 | 0.008459551 | 0.0002415686 | 2.78% | 0.03401903 |
| Shuffled | raw | 0.4386685 | — | — | — | — |
| Difficulty only | raw | 0.3926884 | 0.006152739 | 0.3865357 | 98.43% | 1.302931 |
| Difficulty only | 0.02240195 | 0.00875144 | 0.008557458 | 0.0001939819 | 2.22% | 0.0291882 |
| Known t (benchmark) | raw | 0.2508789 | 0.003179182 | 0.2476998 | 98.73% | 1.08076 |
| Known t (benchmark) | 0.03143705 | 0.008697916 | 0.008453117 | 0.0002447987 | 2.81% | 0.0339759 |

| Method or paired difference | Cosine of average update | Mean batch alignment | 95% interval |
|---|---:|---:|---:|
| Count | 0.775973 | 0.169173 | [0.144393, 0.194092] |
| SNIS | 0.861497 | 0.204045 | [0.177223, 0.232335] |
| Uncorrected | 0.861497 | 0.204045 | [0.177223, 0.232335] |
| Assigned | 0.827155 | 0.183060 | [0.158568, 0.210259] |
| Difficulty only | 0.771494 | 0.165746 | [0.141083, 0.191820] |
| Known t (benchmark) | 0.838737 | 0.185106 | [0.160325, 0.211614] |
| Assigned minus Count | — | 0.013886 | [0.005682, 0.022895] |
| Assigned minus Uncorrected | — | -0.020985 | [-0.032169, -0.010530] |

## Confirmation

### All parameters

| Method | Scale | Batch error | Error of average update | Scatter | Scatter share | Mean length ratio |
|---|---:|---:|---:|---:|---:|---:|
| Count | raw | 244681.6 | 6475.381 | 238206.2 | 97.35% | 1.590914 |
| Count | 0.05017227 | 8270.228 | 7670.602 | 599.6261 | 7.25% | 0.07981976 |
| SNIS | raw | 43610.62 | 1869.125 | 41741.5 | 95.71% | 0.7762957 |
| SNIS | 0.1501109 | 8068.955 | 7128.382 | 940.5725 | 11.66% | 0.1165304 |
| Uncorrected | raw | 43610.62 | 1869.125 | 41741.5 | 95.71% | 0.7762957 |
| Uncorrected | 0.1501109 | 8068.955 | 7128.382 | 940.5725 | 11.66% | 0.1165304 |
| Assigned | raw | 130223.9 | 3209.14 | 127014.8 | 97.54% | 1.253254 |
| Assigned | 0.08195518 | 8201.917 | 7348.803 | 853.1139 | 10.40% | 0.1027106 |
| Shuffled | raw | 203138 | — | — | — | — |
| Difficulty only | raw | 195757.1 | 4505.595 | 191251.5 | 97.70% | 1.400459 |
| Difficulty only | 0.05851928 | 8301.633 | 7646.691 | 654.9421 | 7.89% | 0.08195384 |
| Known t (benchmark) | raw | 126925 | 3061.654 | 123863.3 | 97.59% | 1.243371 |
| Known t (benchmark) | 0.08701376 | 8204.082 | 7266.264 | 937.8182 | 11.43% | 0.1081904 |

| Method or paired difference | Cosine of average update | Mean batch alignment | 95% interval |
|---|---:|---:|---:|
| Count | 0.880010 | 0.248337 | [0.188352, 0.302875] |
| SNIS | 0.896334 | 0.287585 | [0.236890, 0.336297] |
| Uncorrected | 0.896334 | 0.287585 | [0.236890, 0.336297] |
| Assigned | 0.881061 | 0.271821 | [0.218192, 0.322560] |
| Difficulty only | 0.875669 | 0.244293 | [0.184677, 0.298065] |
| Known t (benchmark) | 0.884837 | 0.272271 | [0.218479, 0.322432] |
| Assigned minus Count | — | 0.023484 | [0.008626, 0.040714] |
| Assigned minus Uncorrected | — | -0.015764 | [-0.035575, 0.001805] |

Mean batch alignment falls as scatter rises, so a higher value does not by itself show that the average update points in a better direction. The cosine of the average update is 0.894 for Count and 0.918 for Assigned on discovery, and 0.880 and 0.881 on confirmation; these have no intervals.

### Final RMSNorm gain

| Method | Scale | Batch error | Error of average update | Scatter | Scatter share | Mean length ratio |
|---|---:|---:|---:|---:|---:|---:|
| Count | raw | 0.4930547 | 0.005939239 | 0.4871154 | 98.80% | 1.595939 |
| Count | 0.01961754 | 0.00557184 | 0.005384374 | 0.0001874653 | 3.36% | 0.0313084 |
| SNIS | raw | 0.08436521 | 0.001951213 | 0.08241399 | 97.69% | 0.702659 |
| SNIS | 0.05288253 | 0.005550575 | 0.005320099 | 0.0002304758 | 4.15% | 0.03715839 |
| Uncorrected | raw | 0.08436521 | 0.001951213 | 0.08241399 | 97.69% | 0.702659 |
| Uncorrected | 0.05288253 | 0.005550575 | 0.005320099 | 0.0002304758 | 4.15% | 0.03715839 |
| Assigned | raw | 0.262733 | 0.002969635 | 0.2597633 | 98.87% | 1.179164 |
| Assigned | 0.02987248 | 0.005579532 | 0.005347728 | 0.0002318037 | 4.15% | 0.03522455 |
| Shuffled | raw | 0.4066667 | — | — | — | — |
| Difficulty only | raw | 0.3964059 | 0.004632235 | 0.3917737 | 98.83% | 1.417304 |
| Difficulty only | 0.02240195 | 0.005580742 | 0.005384131 | 0.0001966105 | 3.52% | 0.03175036 |
| Known t (benchmark) | raw | 0.2566428 | 0.002895178 | 0.2537476 | 98.87% | 1.178386 |
| Known t (benchmark) | 0.03143705 | 0.005580726 | 0.005329951 | 0.0002507758 | 4.49% | 0.03704499 |

| Method or paired difference | Cosine of average update | Mean batch alignment | 95% interval |
|---|---:|---:|---:|
| Count | 0.782273 | 0.152670 | [0.099574, 0.199360] |
| SNIS | 0.817424 | 0.177586 | [0.121663, 0.225358] |
| Uncorrected | 0.817424 | 0.177586 | [0.121663, 0.225358] |
| Assigned | 0.790973 | 0.159242 | [0.107539, 0.205434] |
| Difficulty only | 0.772501 | 0.149072 | [0.095859, 0.195342] |
| Known t (benchmark) | 0.796303 | 0.162103 | [0.111560, 0.208295] |
| Assigned minus Count | — | 0.006571 | [-0.004155, 0.016959] |
| Assigned minus Uncorrected | — | -0.018344 | [-0.032823, -0.003977] |
