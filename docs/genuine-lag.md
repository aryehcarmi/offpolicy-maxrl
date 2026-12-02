# Column 3 · Genuine lag

This protocol was set before collecting any column 3 responses. It uses the fixed panels, group size, verifier and analysis in the [mechanism study](mechanism-study.md).

## Outcome

No Fresh lag passed both the drift and overlap gates. The Count fallback passed the drift gate and failed the overlap gate. Column 3 stopped at screening. [Fresh screen](../results/genuine-lag/fresh-screen/README.md) · [Count trajectory screen](../results/genuine-lag/count-trajectory/README.md)

## Targets and sampling

Discovery uses Fresh seed 101 at step 64. Confirmation uses Fresh seed 102 at step 64. Each panel's samplers are the same run's steps 63, 60 and 48 and the pinned untrained Qwen3-0.6B (step 0), giving lags 1, 4, 16 and 64. The model revision is `c1899de289a04d12100db370d81485cdf75e47ca`. The seed-623 manifest SHA-256 is `abdb27fbeeefdae2c9f6cce441811af401e07937f9b6bd4693f8a5cabb556186`. Use the 32 puzzles in manifest order for each panel.

Use float32, temperature 1, a 377-token cap, 64 responses of one puzzle per generation batch, the controlled prompt, and `maxrl.rollout.sample_puzzle`. Score at the target using the recorded sampler token log probabilities and the target's log probability of the same masked tokens. Use the final RMSNorm gain vector when collecting score vectors. Derive independent sampling streams with `stream_seed(62311, "genuine-lag", stage, panel, checkpoint_step, pool, puzzle_id)`, with the sampler step as an integer. Stages are `screen`, `fallback` and `full`. The screening pool is `screen`. Each shard contains one pool at one sampling checkpoint for eight consecutive puzzles. Publish each complete shard by one rename. A published shard is immutable.

## Discovery screen

Collect 256 responses per puzzle at each of steps 0, 48, 60, 63 and 64, totaling 40,960 responses. Rescore every response at step 64 for its log weight. Stop immediately if any step-64 response has an absolute self-rescored log weight above 0.01.

For each of the four lags apply both gates:

1. **Drift.** Within each pool form consecutive halves (draws 0–127 and 128–255). For each puzzle in each half compute the empirical solve rates at the two checkpoints and `u = log(availability(p_new)) − log(availability(p_old))`, using `maxrl.mechanism.availability`. Compute sample covariance across the 32 paired puzzle values from the two halves. For the null, pool all 512 draws for each puzzle into one solve probability and independently simulate 128 Bernoulli draws at that probability for each checkpoint and half. Use 2,000 simulations with seed 62312. Pass only if the observed covariance exceeds both 0.0025 and the null's 95th percentile.
2. **Overlap.** Over a puzzle's 256 stale draws, let K be the number of successes, r be its binary reward, W be exp(log weight), and ESS = (sum rW)² / sum (rW)². A puzzle is usable when K > 0, ESS ≥ 16 and ESS/K ≥ 0.25. Retain all K = 0 puzzles as unusable. In the step-64 pool, count the nonempty groups among the 32 consecutive groups of eight for each puzzle. Usable puzzles must account for at least 80% of all such groups. Also compute the equal-puzzle mean of the stale weighted solve rate (sum rW)/256 minus the direct step-64 solve rate. Its 95% percentile interval must lie wholly within ±0.03. Use 1,000 bootstrap replicates with seed 62313, sampling 256 draws with replacement independently within each puzzle and each pool. Each stale draw carries its reward and its recorded weight.

Select the longest lag passing both gates. Before computing any assigned-versus-Count error or drawing more responses, commit and push the selection and results for all four lags. Report drift covariance and null cutoff, both components of the overlap gate, sampler and target pass@1, K = 0 puzzle counts, the largest successful weight share, mean r(W − 1) and the direct target-minus-sampler pass@1 change, and the weighted-stale-minus-direct rate for every puzzle. For clarity, give the largest successful weight share both within any one puzzle and across all successes in the pool.

## Count trajectory fallback

If all four Fresh lags fail, commit and push that result first. For the **Count trajectory**, use Count seed 101 step 64 on the aryehcarmi workspace as the target and the pinned untrained model as sampler. Reuse exactly the untrained screening responses, rescore them at the Count target, and add 256 responses per discovery puzzle drawn from the Count target. Use the same self-check, gates, statistics and seeds. Commit and push the result before further sampling. A passing fallback fixes Count seed 102 step 64 as the confirmation target and lag 64 for both panels. Stop and report if the fallback fails.

## Selected-condition collection and analysis

For each puzzle, draw 256 old_rate and 512 candidate responses from the selected sampler, and 256 target_rate and 512 reference responses from the target. Save target score vectors and log weights for candidate and reference. The four pools on both panels total 98,304 fresh draws. All use new full-stage streams. Each consecutive group of eight is a batch contribution as in columns 1 and 2.

Merge origin/mechanism-study again before analysis. Analyze discovery only using the recorded weights. Compare count, snis, uncorrected, assigned, shuffled (the same 20 positional permutations, seed 62304) and difficulty. Omit known_t. Use the two independent rate pools for the assigned availability ratio and fit the difficulty ratio on discovery. Average losses over shuffled permutations. Fit the same nonnegative scalar per method by least squares on discovery, and report both scaled and unscaled results. Report batch error and the even/odd mean-update error inner product, with the two primary differences (Count minus assigned and shuffled minus assigned). Use the same 1,000 paired bootstrap replicates (seed 62305), independent candidate/reference even/odd resampling and within-puzzle rate resampling. Hold fitted scalars and the difficulty ratio fixed. Repeat the scaled contrasts leaving out each puzzle in turn from both candidate and reference. The [column 1 and 2 analysis](mechanism-study.md#analysis) gives the equations and normalization.

Draft predictions.md from discovery and stop for approval. Confirmation responses remain sealed for analysis. The later full-model check is fixed now and deferred: compare candidate batches 0, 9, 18, 27, 36, 45, 54 and 63 of each panel against the mean of the same eight reference batches on that panel.

## Execution and spending

Run CPU tests first. Time one discovery screen shard (step 64, chunk 0) on one Modal A10 in acarmi. Project the cost of all of column 3 from that measurement, including scoring and the possible fallback. Stop if the projection exceeds $200 or if cumulative column 3 spend reaches $200. Cap concurrent GPUs at eight, including any concurrent descriptive baseline. Read checkpoints from the matrix Volume and write column 3 data only under genuine-lag/. The separate untrained matrix-test baseline belongs to part D. The matrix trajectories and frozen results are final.
