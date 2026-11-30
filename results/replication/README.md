Both rows meet the fixed agreement band: our three-seed means are within 5.5 percentage points of the published 20.9% (`is`) and 32.0% (`is_sc`). This criterion was committed before GPU training in implementation commit [`3417041`](https://github.com/aryehcarmi/offpolicy-maxrl/commit/3417041ecbc06c763855d4100bca29fc523252e1). It is a mean agreement criterion, not a claim that each seed or trajectory matches.

All runs used the authenticated Modal workspace **`changxig`**, one exact H100 each, the pinned upstream commit `98e8f9fa15200f294c9395626969f745771ee460`, Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, and the published `fa3_liger` kernels. Training and evaluation used the existing frozen protocol and wrapper. The supplied initial-model reference is 8.2%; this phase did not launch an additional initial-model evaluation.

Each accuracy below is from 512 completions (64 puzzles, eight samples). Time is the full worker wall time, including the kernel check, training, checkpoint copy, and evaluation. Estimated cost uses the reserved resources at $4.5844/hour; metered cost is Modal's app-attributed CPU, H100, memory, and egress usage before credits and allowances.

| Method | Seed | Authors | Ours | Correct / 512 | Worker minutes | Estimated USD | Metered USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `is` | 0 | 16.99% | 27.34% | 140 | 28.67 | $2.1903 | $2.2031 |
| `is` | 1 | 25.20% | 21.88% | 112 | 36.48 | $2.7872 | $2.8093 |
| `is` | 2 | 20.70% | 17.97% | 92 | 29.49 | $2.2532 | $2.2715 |
| `is_sc` | 0 | 30.27% | 32.62% | 167 | 32.67 | $2.4962 | $2.5148 |
| `is_sc` | 1 | 33.79% | 32.81% | 168 | 28.86 | $2.2054 | $2.2202 |
| `is_sc` | 2 | 32.23% | 29.30% | 150 | 29.18 | $2.2292 | $2.2456 |

Authors' exact fractions were independently checked in the pinned upstream [`steps.csv`](https://github.com/Skylanding/Training-Inference-Mismatch/blob/98e8f9fa15200f294c9395626969f745771ee460/results/deviation_0.6b/steps.csv), column `acc_run`, step 40, runs `s2_stale64_tis_seed<k>` and `s2_stale64_tis_sc_seed<k>`. [authors-step40.json](authors-step40.json) records those values and the source CSV hash.

| Method | Our mean ± sample SD | Published mean | Difference | Fixed band | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| `is` | 22.40% ± 4.71 pp | 20.9% | +1.50 pp | ±5.5 pp | Replicated |
| `is_sc` | 31.58% ± 1.98 pp | 32.0% | -0.42 pp | ±5.5 pp | Replicated |

The sample SD uses three seeds and denominator n−1. The original wrapper's [summary.json](summary.json) retains its seed t intervals and paired `is_sc - is` comparison (mean improvement 9.18 percentage points). These intervals are wide with three seeds. Per-seed differences are reported without tuning or rerunning a completed run; no causal explanation for the differences has been established.

Six-worker wall time totals **3.0891 H100-worker hours** across concurrent jobs. The six worker estimates sum to **$14.161632**. Metered GPU-app usage is **$14.26455036**; CPU preparation is **$0.06998989**, including the failed FA3 build and successful retry. Their total is **$14.33454025** (about **$14.33**). The preparation total already contains the successful CPU worker; its separate estimate must not be added again. [billing.json](billing.json) was collected at 2026-11-30T08:53:33.365147+00:00; usage can lag, these are pre-credit figures rather than an invoice, and continuing Volume storage is excluded. Rates are recorded in [pricing.json](pricing.json).

The two seed-0 jobs both completed without error above 8.2%. The recorded projection for all six runs was $14.22387577, below the $50 limit; see [seed0-gate.json](seed0-gate.json). Only then were the four remaining jobs launched together. All six commands used `modal run --detach`, and maximum GPU concurrency was four. No preemptions or training retries were observed.

All eight attributed apps (two CPU build/preflight apps and six GPU apps) were verified stopped with zero live containers at **03:53:20–03:53:32 EST on November 30, 2026**; [shutdown-checks.json](shutdown-checks.json) contains the exact IDs and responses. The `li-replication` Volume and cached image remain available.

The CPU image build, including FlashAttention-3, and `li_replication.py train --method is --seed 0 --dry-run` passed without a GPU after the single permitted GNU compiler fix. FA3's ABI check found 49 `aoti_torch_*` symbols and zero Torch C++ symbols. Each of the six GPU jobs passed the upstream FA3 forward/backward kernel check before training. The local pre-GPU checks passed **65 tests, zero skipped**, including **19 independent multiplier tests**, with four pre-existing Modal deprecation warnings. Exact validation details are in [validation.json](validation.json), and the CPU attempt is in [cpu-preflight.json](cpu-preflight.json).

Observed setup and execution differences are recorded in [operational-notes.json](operational-notes.json):

- The documented, guarded upstream project metadata rename (`tim-verl-env` → `verl-main-cu129-env`) was needed for `uv sync --frozen`. The pinned upstream tracked diff contains only that metadata rename; the local repository's existing files were not edited.
- The first CPU FA3 build failed when PyTorch detected an unusable `clang++` version 0.0.0. The one fix selected GCC/G++ 13.3.0 via `CC`, `CXX`, and `CUDAHOSTCXX`. Compilation used eight jobs instead of the upstream default 32, two nvcc threads, and an 8-core/64-GiB CPU builder. FA3 source and numerical build configuration were preserved.
- Runtime was one NVIDIA H100 80GB HBM3 per worker, driver 620.70.06, eight CPU cores and 32 GiB, with a two-hour timeout and two-second idle window. The upstream environment README documents H100/B200 nodes and tested driver 535.129; the exact hardware and driver for each published seed are unspecified. `H100!` disabled automatic GPU upgrades and there was no fallback.
- Run names and paths followed the supplied wrapper. Training wrote scheduled checkpoints to worker scratch, then copied the full step-40 checkpoint to the Volume and verified file hashes; earlier checkpoints were not retained on the Volume. All six step-40 trees contain 11 files, about 4.78 GB each.
- The evaluation driver closed its own cached vLLM engine after the unchanged evaluator returned. This is process cleanup; sampling, refit, rewards, and evaluation settings were preserved.
- Frozen dependencies emitted nonfatal NUMA-affinity and Numba/NumPy compatibility warnings. Required FA3 checks and the selected inference path succeeded. The `is_sc` seed-2 local CLI also timed out draining final app logs after downloading verified artifacts, then exited zero. The completed worker and stopped app were verified, and the run was not repeated.

No optimizer, data, kernel, sampling, score-centering, seed, checkpoint-step, or agreement-band changes were made. The independent proof concerns uncapped success-only updates and does not claim to prove equivalence for the centered and capped Li trainer. See [the derivation](../../docs/multiplier-derivation.md) for its sampler-support assumption and scope.

Each `li_<method>_seed<seed>/` directory contains the original `evaluation.json`, original worker `attempt.json`, and `checkpoint-manifest.json`. [comparison.json](comparison.json) provides full-precision comparisons, cost totals, and durable Volume paths. [artifact-verification.json](artifact-verification.json) records independent log SHA-256 checks and remote checkpoint file-size agreement with the worker's hash manifests. The full logs and checkpoints remain in the Volume; large checkpoints are not copied into Git.

The existing summary command completed successfully:

```bash
.venv/bin/python scripts/li_replication.py summary --out runs/replication
```

The six original records and all report evidence are added with `git add -f results/replication/`. The branch contains newly added files only; `.gitignore` is unchanged.
