# Pinned Li training replication

## Decision fixed before GPU runs

Reproduce the `is` and `is_sc` rows using training seeds 0, 1, and 2. A row
counts as replicated when the absolute difference between our three-seed mean
and the published row is **at most 5.5 percentage points**, including the
boundary. The published references are **20.9%** and **32.0%**. This agreement
band is fixed before any GPU training run; misses are reported without tuning,
repeating completed runs, or changing the band.

The initial-model reference is 8.2%. The independent success-only Count proof
and tests are separate from this published trainer, which uses centered
advantages and capped token-level importance sampling.

## Protocol and additions

The protocol remains in `configs/replication/li_frozen.json`, upstream commit
`98e8f9fa15200f294c9395626969f745771ee460`, with immutable Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca`. Neither that file nor the existing
trainer/evaluator wrapper, initial launcher, lockfile, or ignore rules is edited.

`scripts/modal_li_training.py` adds two distinct apps:

- `li-training-build-preflight` has only a CPU function. The image uses the
  initial launcher's CUDA 12.9.1 / Python 3.12 recipe and guarded project-name
  rename. The upstream environment build and data generator run unchanged.
  The upstream FA3 build runs on CPU with CUDA build tools, eight compile jobs,
  two nvcc threads, eight CPU cores, and 64 GiB. These concurrency and build
  resource choices do not change the kernel sources or numerical configuration.
  The importable build function is in the new `scripts/li_fa3_build.py`, copied
  into the image explicitly. The first CPU build failed before compilation
  because PyTorch detected an unusable `clang++` version (`0.0.0`). The single
  permitted build fix explicitly selects `/usr/bin/gcc` and `/usr/bin/g++` for
  `CC`, `CXX`, and `CUDAHOSTCXX`; it does not patch the upstream build script.
  The GPU-only `envs/fa3/check_fa3.py` is deferred to GPU jobs.
- `li-training-replication` runs one `(method, seed)` pair per job on **one exact
  H100**, with no fallback. Modal's `H100!` spelling also disables the automatic
  H200 upgrade. Each worker requests eight CPU cores, 32 GiB, and a **7,200-second
  timeout**, with a short two-second idle window after the call. It verifies the
  hardware and runs the upstream FA3 forward/backward check before training.

The worker explicitly sets `KERNELS=fa3_liger` and `N_GPUS=1`. It invokes the
unchanged wrapper's `train` and then `evaluate` actions. The published launcher
controls all optimizer, reward, response, sampling, score-centering, and
checkpoint settings: 40 updates, learning rate 0.01, checkpoint frequency five,
64 puzzles by eight responses, fixed initial sampler for the 40 updates,
SGD, group-mean advantages, no standard-deviation normalization, token-mean
loss, and token importance ratios capped at two. `is_sc` retains top-128 score
centering. The evaluator retains the published 64-puzzle/eight-response setup.

`scripts/li_evaluation_process.py` runs the wrapper with `runpy` and the same
arguments. After the evaluator returns, it explicitly closes its own cached
vLLM engine through the pinned vLLM shutdown API. This addresses the idle-engine
exit wait observed in the initial-model run. It changes process cleanup after
evaluation, not generated responses, weights, rewards, or evaluation settings.
An unsuccessful kernel check never silently switches kernels.

## Local checks and CPU build

Work on `li-replication`, started at `origin/main` commit
`997314d180b24fc12c14236e2107175162cb3510`. Only newly added files belong in
these commits. Do not inspect the `mechanism-study` branch or its files.
The independent proof uses only `docs/methods.md` and `docs/toy.md`.

```bash
uv sync --frozen --python 3.12 --extra study --extra test
uv tool install 'modal==1.6.4'
# Also make the pinned client importable to the local Li tests and use a
# Python 3.12 CLI for Python 3.12 image-build function serialization:
uv pip install --python .venv/bin/python 'modal==1.6.4'
.venv/bin/python -m pytest -q tests/test_multiplier_independent.py \
  tests/test_li_training_launcher.py tests/test_replication.py \
  tests/test_modal_li_initial.py
.venv/bin/modal profile current
.venv/bin/modal run --detach scripts/modal_li_training.py::cpu_app
```

The expected, authenticated workspace is **`changxig`**. Local entrypoints
refuse any other active profile. No token is logged, exported, or copied into
the project. The CPU app builds the full FA3 image, confirms CUDA is unavailable
on its worker, and invokes `li_replication.py train --method is --seed 0
--dry-run`. It checks the emitted command for FA3, 40 steps, and 64 by eight
sampling. It does not run a kernel check or GPU training.

If FA3 compilation actually requires a GPU, record that evidence and move the
build to the first authorized GPU job. After a FA3 build or kernel-check failure,
try only **one** justified fix, then stop if it still fails. A different kernel
requires user approval. After a non-kernel run failure, retry once and then stop.

Commit and push the tested additions **to `li-replication`**, then report the
commit, test results, and CPU build/dry-run result. If the push is refused, stop;
do not start the GPU phase or push to `main`.

## GPU order and cost gate

After the successful code push, launch these two commands together and record
their exact `ap-...` IDs from the CLI output:

```bash
.venv/bin/modal run --detach scripts/modal_li_training.py::app --method is --seed 0
.venv/bin/modal run --detach scripts/modal_li_training.py::app --method is_sc --seed 0
```

Report both seed-0 accuracies, worker wall times, and costs. Continue only if
both completed without error, both accuracies exceed **8.2%**, and the projected
cost of all six runs is **at most $50**. Project each method's three-seed worker
cost from its seed-0 measurement, adding incurred retry/preemption costs and
separately measured preparation costs. Otherwise stop and report the gate that
failed. Query current workspace rates rather than assuming these notes' prices.

If the gate passes, launch seeds 1 and 2 of both methods together, with at most
**four H100 jobs** active. Every GPU command uses `--detach`. A successful
attempt is never repeated; recover its artifacts instead. The local guard
refuses an existing completed run, an unresolved running snapshot, or more than
one explicit failure retry. `--retry` only enables the permitted failure retry;
it never overrides a completed run. Modal preemption reruns the worker with a
new attempt ID; treat the superseded snapshot as preempted, not as an ordinary
failure, and include all its billed cost in the total.

## Durable artifacts and recovery

The `li-replication` Volume retains unique UTC/UUID attempt directories:
`li-training-<method>-seed<seed>-<timestamp>-<id>/`, with CPU attempts prefixed
`li-build-preflight-`. Every attempt starts by committing `run.json` and
`run.log`; progress, elapsed time, and estimated worker cost are snapshotted
every 30 seconds, even during a silent child process. Final logs have a SHA-256
recorded in the final attempt record. Python interruptions and ordinary
exceptions are recorded as failures; a hard preemption can leave a running
snapshot. The final Volume commit is required, not best effort.

Training/checkpoint conversion run on local worker storage. After training,
the complete `ckpt/global_step_40/` tree is copied to the Volume, every file is
hashed, and the copy is checked against the local tree before evaluation. Other
checkpoint steps are generated by the unchanged trainer but are not retained
on the Volume. On success, the Volume also contains the original
`li_<method>_seed<seed>/evaluation.json`, logs/samples, and attempt metadata.
Workers record actual GPU/driver information, pins, upstream tracked diff,
kernel-check status, app ID, worker resources, rate, elapsed time, and cost.

The client reads the committed Volume record and original log, verifies their
agreement and SHA-256, and downloads the small artifacts to
`runs/replication/<attempt-id>/`. It also writes the original evaluator output
to `runs/replication/li_<method>_seed<seed>/evaluation.json` for the summary.
Checkpoints stay on the Volume. Disconnects do not justify a new training run:

```bash
modal volume ls li-replication
modal volume get li-replication ATTEMPT_ID runs/replication/
```

Inspect only our recorded App IDs. After work finishes, verify each with
`modal app info APP_ID` and `modal container list --app-id APP_ID`. Stop an
orphaned, finished/abandoned app only by its exact attributed ID. Retain the
Volume and cached images and leave other users' apps untouched.

## Final records and report

Run the existing summary without importing the training/GPU environment:

```bash
.venv/bin/python scripts/li_replication.py summary --out runs/replication
```

Commit the six original evaluator JSON records and summary beneath the new
`results/replication/` directory, with worker attempt/cost evidence and a report
of each seed, three-seed mean, sample SD, agreement-band decision, time, cost,
and every observed deviation. Preserve the existing wrapper's paired comparison
and t intervals. Use **`git add -f results/replication/`**, because that output
directory is ignored; do not change `.gitignore`.

Beside our seed results, report the authors' own step-40 accuracies from
`results/deviation_0.6b/steps.csv` at the pinned upstream commit, column `acc_run`:

| Method | Seed 0 | Seed 1 | Seed 2 | Published table row |
| --- | ---: | ---: | ---: | ---: |
| `is` (`s2_stale64_tis_seed<k>`) | 16.99% | 25.20% | 20.70% | 20.9% |
| `is_sc` (`s2_stale64_tis_sc_seed<k>`) | 30.27% | 33.79% | 32.23% | 32.0% |

The CSV's exact fractions are respectively
`[0.169921875, 0.251953125, 0.20703125]` and
`[0.302734375, 0.337890625, 0.322265625]`. The fixed agreement comparison uses
the published **20.9%/32.0%** rows, not a replacement computed from their rounded
seed displays. Published figures are reference values until our jobs complete.

## Pre-GPU verification on November 30, 2026

- Independent multiplier checks: **19 passed**. The complete requested local
  set (new tests plus the existing Li tests): **65 passed, zero skipped**,
  with four deprecation warnings from the existing Modal test assertions.
- The CPU image build, including FA3, and the `is` seed-0 training dry-run
  **passed** after the single documented GCC toolchain fix. FA3's upstream ABI
  guard found 49 `aoti_torch_*` symbols and zero Torch C++ symbols. No GPU was
  used, and the GPU kernel check was not run in this phase.
- Failed build app: `ap-QU2TZHs3O0mpp2SaFdy6wM`. Successful build/preflight
  app: `ap-MrhxqgApQVaQXXiTooqUFI`. Both were confirmed stopped with zero
  live containers at 02:35:49–02:35:50 EST (07:35:49–07:35:50 UTC).
- Successful CPU worker attempt:
  `li-build-preflight-20261130T073430401173Z-e53550d419c6`, worker wall time
  15.832887 seconds, estimated worker-only cost $0.002790 at $0.6344/hour.
  Its downloaded log SHA-256 is
  `e2023e8c06235b11f3be011af869c8e84db7705515f31027435c6c07f73a4e9d`.
- The app-specific billing report collected at 07:35:52 UTC showed combined
  metered preparation cost **$0.06998989**, including the failed build,
  successful build, CPU worker, and egress, before credits/allowances. That
  total already includes the CPU worker estimate above; do not add it twice.
  Billing can lag, so refresh the two app rows when making the GPU cost gate.
- Raw launch/build logs, billing rows, and attributed App IDs are retained in
  ignored `runs/replication/li-training-admin/`. No pre-existing tracked file
  was changed. The [replication results](../results/replication/README.md) give the final GPU accuracies for both methods.
