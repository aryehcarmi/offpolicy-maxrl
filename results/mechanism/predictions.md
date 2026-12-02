# Predictions for the confirmation panel (mechanism study, columns 1 and 2)

Written on 1 December 2026, after the discovery analysis (commit 96847ae) and before any
confirmation response was analyzed. Approved by Aryeh Carmi.

Known when this was written: the training matrix and its test result, the column 3 screen
(no genuine-lag condition passed; 5d2589e), and the discovery results quoted below.
Frozen for confirmation: results/mechanism/discovery/frozen.json (sha256 7450c782fa0101f48142d73eb25aa2b70b2d51154933d3af23d71ba42f45035a).

Intervals are the 95% bootstrap intervals of docs/mechanism-study.md. "Unresolved" means the
interval includes zero.

## Predictions
Column 2, induced drift
1. Raw batch error, count minus assigned: positive and resolved
   (discovery +0.268, interval 0.205 to 0.331).
2. Raw batch error, shuffled minus assigned: positive and resolved
   (discovery +0.164, interval 0.121 to 0.213).
3. Scaled batch error, both primary differences: unresolved
   (discovery +0.000038 and +0.000043, under 1% of the error).
4. Raw batch error is lowest for SNIS and Uncorrected and highest for Count.
5. Mean-update error, both differences, raw and scaled: unresolved.
Column 1, no drift
6. Scaled batch error, both primary differences: unresolved.
7. Raw batch error, count minus assigned: negative or unresolved. The estimated correction
   does not help when nothing drifted.

## What counts as failed or uninformative
- The analysis is invalid if a protocol check fails, a shard hash differs, or a rescored log
  weight is beyond 0.01.
- A prediction fails when the confirmation result does not match it.
- An unresolved difference is reported as unresolved, never as equivalence.

## How results will be read
- Predictions 1 and 2 holding while 3 stays unresolved: the correction repairs Count's scale
  under induced drift and shows no value beyond one global scale.
- Beating shuffled but not scaled Count does not show value beyond a global scale.
- Beating both but not the difficulty control does not show value from each puzzle's own
  change.
- A lower mean-update error without a lower batch error is a bias-variance result, not a
  recommendation to train with the correction.
- Column 2 is induced drift only. No genuine-lag condition was usable.
- known_t is a benchmark that uses an estimated solve rate. It is not an oracle.
- The fitted scalars minimize single-batch error offline. They are not tuned training rates.

## Full-model check, fixed now
Column 2 of each panel, candidate batches 0, 9, 18, 27, 36, 45, 54 and 63, against the mean
of the same-numbered reference batches. Compare final RMSNorm, all parameters, attention
parameters and MLP parameters, raw and with the frozen scalars.
