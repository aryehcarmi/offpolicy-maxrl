# Sorting permutation rescoring

Run from the existing sorting kit directory. Set `SOURCE_ROOT` to the repository containing this script. On Windows, use the Ubuntu WSL2 installation that runs the kit.

```sh
.local/host/bin/python "$SOURCE_ROOT/tools/sorting_permutations/run.py"
```

The command uses the kit’s registered Modal profile and reads its existing `countdown-maxrl` volume. It requests one A10 at a time for inference. Each arm is eligible once its step-64 completion receipt and checkpoint are available. To see which checkpoints are ready before requesting a GPU, append `--check-only`.

The summary is `workspace/permutation-validation/permutation-means.csv`. Each scored row averages exact solve probability over 128 validation number sets and six assignments per set. Each job’s JSON lists the six probabilities for each number set, in lexicographic order of the values assigned to A, B, and C. A policy whose output distribution ignores the numbers has mean solve probability one-third across these assignments.

The summary covers seeds 201–205. Repeated invocations reuse verified local results and reconnect to interrupted calls.
