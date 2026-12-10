# Off-policy MaxRL

Does assigning a stale batch’s correction to the right puzzles improve the update beyond what one tuned learning rate can recover? Does SNIS beat Count in training on Countdown? The second question was the primary training contrast fixed in the midway report. [Research log](docs/research-log.md)

In the controlled Qwen3-0.6B runs on Countdown, Count divides the importance-weighted sum of successful responses’ score vectors by the number of successes for each puzzle. SNIS divides the same sum by the total importance weight of those successes.

| What was run | Result |
|---|---|
| Two-prompt toy model | In the shared-parameter case with large changes in solve rate and composition of successes, the angle to the expected Fresh update was 6.95° for Count and 59.10° for SNIS. [Poster numbers](results/poster/numbers.md#two-prompt-toy) |
| Training comparison | Mean test pass@1 was 47.15% for Fresh, 29.69% for Count, 28.35% for SNIS and 27.56% for Uncorrected. The untrained baseline scored 11.74%. SNIS minus Count averaged −1.33 percentage points (paired 95% t interval across training seeds −3.93 to +1.26). [Matrix results](results/matrix/results.md) |
| Li et al. replication | Mean held-out completion accuracy was 22.40% for capped importance sampling and 31.58% with score centering. [Replication results](results/replication/README.md) |
| Mechanism study, columns 1 and 2 | The study compared no drift and induced drift. On induced-drift confirmation, Count’s batch error minus the error with each puzzle’s own correction was +0.2303217 before scaling and −7.692013e-06 after applying one discovery-fitted scale per method. The scaled interval included zero. [Mechanism results](results/mechanism/) |
| Genuine-lag screen | At the longest lag, usable puzzles accounted for 0.00% of nonempty target groups on the Fresh trajectory and 25.89% on the Count trajectory. No condition passed both the drift and overlap gates. [Screen results](results/genuine-lag/) |
| Full-model check | On the registered confirmation batches, Count had 5.078142 times Uncorrected’s raw batch error over all parameters. Count with each puzzle’s own correction had 2.645456 times Uncorrected’s error. [Full-model results](results/mechanism/full-model/) |
| Full-model extension (64 batches) | On confirmation across all parameters, raw batch error relative to Uncorrected was 5.610597 [5.014179, 6.13603] for Count and 2.986059 [2.686863, 3.240511] for Count with each puzzle’s own correction (95% intervals). In the exploratory comparison with one scale per method fitted on discovery, Count’s scaled batch error minus the error with each puzzle’s own correction was +68.31122 [−4.616721, +139.8047]. The interval includes zero. Uncorrected had the lowest scaled error (8068.955); SNIS equals Uncorrected for every group under induced drift. In the descriptive split added after the results were read, scatter between batches accounted for 97.35% of Count’s raw batch error. [Confirmation results](results/mechanism/full-model/extension/confirmation/README.md) · [Error split](results/mechanism/full-model/extension/split/README.md) |
| Frozen lag-window study (December 9) | Across five paired seeds, assigning each puzzle its own multiplier instead of a shuffled one changed held-out pass@8 by +26.9 percentage points on sorting (exact multiplier, 95% paired interval +24.7 to +29.2) and −0.2 points on Countdown (estimated multiplier, −0.9 to +0.4). [Study results](results/lag-window/) · [Paired test comparisons](results/lag-window/paired-test-comparisons.csv) |
| Sampler age, learning rate, and weight capping · added Dec 10, exploratory | On untouched puzzles, short-lag capped Count beat tuned Count by 3.84 pass@1 points on Countdown. On sorting, the exact multiplier tracked same-rate Fresh on pass@8. [Results and five-seed comparisons](results/lag-window-dec10-exploratory/) |

## Known limits

### Original Countdown training matrix

- Tuning used one seed per cell. Fresh, SNIS and Uncorrected selected the highest learning rate tried, `9e-6`. [Tuning scores](results/poster/numbers.md#learning-rate-tuning)
- Count and SNIS each used five training seeds. Fresh and Uncorrected each used three. [Test results by seed](results/poster/numbers.md#individual-training-seeds)
- The main runs lasted 128 updates. The stale samplers used a single refresh interval of 64 updates. [Matrix design](docs/matrix.md)
- The share of test responses that reached the 377-token cap without an end-of-sequence token ranged from 34% to 48% across trained methods, averaging over seeds. [Answer breakdown](results/matrix/answer-breakdown.md)

### Other study limits

- The mechanism study and full-model check used induced drift at the untrained model. The genuine-lag column stopped at screening. [Mechanism protocol](docs/mechanism-study.md) · [Genuine-lag protocol](docs/genuine-lag.md)
- The controlled update uses no baseline or score centering. [Methods](docs/methods.md)

## Installation

From a fresh Git clone with full history, use Python 3.12.3 and uv. Prepare the pinned Countdown splits once before running the tests.

```bash
uv sync --frozen --all-extras
source .venv/bin/activate
uv pip install --python .venv/bin/python 'modal==1.6.4'
python -m maxrl.data --out data --seed 623
python -m pytest -q
```

The launcher tests import the pinned Modal SDK locally. To include the shipped-recipient compatibility check, set `LAG_SORTING_RECIPIENT_CONTROL` to the path of `project/scripts/lag_portable_control.py` from the original sampling kit before running pytest. Without the kit, that case is skipped.

For the toy experiments and tests without model dependencies:

```bash
uv sync --frozen --extra study --extra test
```

The controlled environment is pinned in [uv.lock](uv.lock). CUDA runs need a driver compatible with the locked PyTorch build. For the initial Li et al. evaluation, `scripts/modal_li_initial.py` runs the published 64-puzzle, eight-response check on Modal. See the [replication guide](docs/replication.md) for the CPU preflight, GPU command, output retrieval and Linux setup. Tested versions and external commits are listed in [sources](docs/sources.md).

## Toy experiments

```bash
python -m maxrl.toy --checks-only
python -m maxrl.toy --output runs/toy
```

Routine runs write to the ignored `runs/toy/` directory. The committed `results/toy/` files are reference outputs; last-digit floating-point values and figure bytes can differ across platforms.

The enumerator computes exact finite-group means, squared bias and variance for four-outcome softmax policies. Gradients use four free logits. See the [definitions and check cases](docs/toy.md), [results table](results/toy/moments.csv), [bias and variance figure](results/toy/bias-variance.png), and [batch direction figure](results/toy/batch-direction.png).

## Training matrix on Modal

Use one checkout of the reviewed commit for both accounts. In the shell below, `MODAL_PROFILE=acarmi` and `MODAL_PROFILE=aryehcarmi` select authenticated profiles for the workspaces of the same names. Clear any `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` overrides when using profiles. Run one stage at a time. For each paired stage, start the second launch from another terminal in the same checkout after the first prints `Stage handed to Modal coordinator`. Wait for both accounts to finish that stage before advancing.

```sh
# Define these functions in each terminal.
collect() { modal run scripts/modal_countdown.py --stage matrix --matrix-stage collect; }
launch()  { modal run --detach scripts/modal_countdown.py --stage matrix --matrix-stage "$@"; }

# Screen (three Fresh trials, all on acarmi)
MODAL_PROFILE=acarmi collect
MODAL_PROFILE=aryehcarmi collect
MODAL_PROFILE=acarmi launch screen --methods fresh,uncorrected

# Tune (after screen finishes)
MODAL_PROFILE=acarmi collect
MODAL_PROFILE=aryehcarmi collect
MODAL_PROFILE=acarmi launch tune --methods fresh,uncorrected
MODAL_PROFILE=aryehcarmi launch tune --methods count,snis

# Main (after tuning finishes on both accounts)
MODAL_PROFILE=acarmi collect
MODAL_PROFILE=aryehcarmi collect
MODAL_PROFILE=acarmi launch main --methods fresh,uncorrected
MODAL_PROFILE=aryehcarmi launch main --methods count,snis

# Test (after main finishes on both accounts)
MODAL_PROFILE=acarmi collect
MODAL_PROFILE=aryehcarmi collect
MODAL_PROFILE=acarmi launch test --methods fresh,uncorrected
MODAL_PROFILE=aryehcarmi launch test --methods count,snis

# Compare locally after collecting both sets of test results.
MODAL_PROFILE=acarmi collect
MODAL_PROFILE=aryehcarmi collect
python -m maxrl.compare --root runs/matrix > runs/matrix/primary-result.json
```

Each workspace has its own `countdown-maxrl` Volume and sees only its own trials. Collecting both into the same `runs/matrix/` tree gives the local planner both sets of inputs. If a required result from the other account has yet to be collected, the planner stops. The first `main` launch creates the freeze from the combined trials. The second uploads the same `frozen.json` bytes to its own Volume.

The first real launch with `--methods` records the set in `matrix/methods.json` on its Volume. Subsequent launches use the recorded set by default and refuse a conflicting set. On a Volume without a record, omitting `--methods` selects all four methods and leaves the record absent. Each workspace allows up to 10 running and newly requested matrix trials combined. Each workspace runs six, eight or ten tuning trials. The 20-trial grid uses all 10 GPUs on both workspaces during tuning. During `main`, `acarmi` runs six and `aryehcarmi` uses all 10 GPUs. Run no other GPU jobs on `aryehcarmi` during `main`.

Each launch runs a CPU preflight and passes eligible planner commands to a remote coordinator. In the disconnect check, the client was interrupted once after all three Fresh screen trials printed `started`. Modal reported “The detached App will keep running”. Two minutes later, `collect` on `acarmi` showed all three trials `running`. [Screen app](https://modal.com/apps/acarmi/main/ap-sJTTuDEolyqsepsJ2OM7qh)

The latest attempt sets the trial state. **Done** requires a finished record, `output/run.json`, and either completion or a numerical failure. **Running** means its recorded Modal call is still in progress. **Failed** covers all other attempts, including interrupted workers. To retry a failed trial, repeat the same stage command on its owning account. The launcher skips done and running trials. To force one trial, add its path, such as `--rerun tune/count-0` on `aryehcarmi`. Add `--dry-run` to preview dispatch and check the limit without starting workers or creating an ownership record. Standalone `collect` takes no `--methods` option. It reports state, attempt ID, UTC times and estimated worker cost, verifies downloaded files against their SHA-256 inventory and publishes them under `runs/matrix/`. Logs and small artifacts go under `runs/countdown/`. Checkpoints stay on their owning Volume. [Matrix stages and recovery](docs/matrix.md#run-the-matrix-on-modal)

## Midway pilot (historical)

### Countdown pilot

Use the pinned seed-623 splits from [Installation](#installation).

Before training, evaluate the initial model with the controlled prompt and verifier:

```bash
python -m maxrl.evaluate --config configs/pilot.json --manifest data/manifest.json \
  --out runs/initial-eval --device cuda --dtype float32 --generation-batch 8 --score-batch 1
```

This generates 1,024 responses without updating weights. Inspect `metrics.json` for pass@1, pass@8, the success-count histogram, and zero/one-success frequencies; inspect saved responses for formatting errors. If almost every group has zero successes, investigate before paying for training. This is a separate sample from the pilot's step-zero evaluation.

Then run the 16-update Count pilot and print its report:

```bash
python -m maxrl.train --config configs/pilot.json --manifest data/manifest.json \
  --out runs/pilot --device cuda --dtype float32 --generation-batch 8 --score-batch 1
python -m maxrl.report --pilot runs/pilot
```

The pilot uses seed 17, a frozen initial sampler, SGD at 0.001, and 32 puzzles with eight responses each per update. Validation uses 128 puzzles with eight responses each at steps 0 and 16: 4,096 training and 2,048 evaluation responses in total.

Set `--device`, `--dtype`, `--generation-batch` and `--score-batch` for the available hardware. Use the same precision and batch settings across matched methods. Add `--hourly-usd` to record the machine's actual hourly price. The [diagnostic guide](docs/diagnostics.md) gives the next commands for the 2,048-response midpoint panel and full-model gradient check.

The trainer has no resume support. The pilot resource table records training and update times. The initial validation records evaluation cost and throughput on an A10. [Initial validation timing](results/midway/initial-eval/resources.csv)

### Run the pilot on Modal

Check the active profile from the repository root and select one stage per invocation.

```bash
modal profile current
modal run --detach scripts/modal_countdown.py --stage pilot
```

Use `--stage initial-eval` for the initial validation or `--stage preflight` for the CPU checks alone. Before each GPU job, a CPU worker verifies the seed-623 manifest and its shards on Volume `countdown-maxrl` and runs the test suite in the frozen image. The launcher requests one A10, two CPU cores and 16 GiB of memory. It checks CUDA and records the total hourly machine rate from `modal billing rates --json`. Each new `attempt.json` records the checkout's Git commit and whether it had uncommitted changes at launch.

The worker writes experiment output to local disk for hard-link support, copies available files to a unique Volume folder on success or failure, and checks the saved pilot checkpoints against the local files. During generation and training it samples GPU utilization and memory to `gpu.csv` about every 30 seconds. Checkpoints and raw response shards stay on the Volume. Small logs and summary inputs download to `runs/countdown/<attempt-id>/`. The initial validation summary goes in `results/midway/initial-eval/`. A completed pilot produces the report, budget projection and their inputs in `results/midway/pilot/`.

To retrieve a finished attempt after a disconnect, find its ID with `modal volume ls countdown-maxrl /`, then use `modal run scripts/modal_countdown.py --recover-attempt <attempt-id>`. This retrieves the small files without launching another worker. For a later midpoint run, use `--stage midpoint --pilot-attempt <completed-pilot-attempt-id>`. The worker checks that its GPU type matches the pilot's before collecting any responses.

### Replay the pilot's first update

The [pilot at SGD rate 0.001](results/midway/pilot-lr-0.001/report.md) lost all validation successes. To measure the effect of the first update, replay its two saved training batches on the A10.

```bash
modal run --detach scripts/modal_countdown.py --stage replay \
  --pilot-attempt pilot-20261118T190958601132Z-b80c6ef23f1c
```

Each trial starts at the pinned initial weights and applies the trainer's first-batch SGD gradient once. The table compares the increase in the trainer's objective, with the original success weights held fixed, to the learning rate times the squared gradient norm. The second batch supplies held-out full-response log probability ratios against the actual frozen sampler. The fraction inside ±0.1 counts each response once. The projection of the float32 parameter change onto the intended step measures how much of that step survived rounding.

The [original six-rate replay](results/midway/replay/original/rates.csv) tested 1e-6 through 1e-3. At the smallest rate, it realized 77.90% of the predicted gain and 86 of 256 held-out log ratios were inside ±0.1. This triggered that grid's 80% minimum-gain stop rule.

Add `--grid low` to the Modal command to test 5e-8, 1e-7, 1.5e-7, 2e-7, 3e-7, 5e-7 and 1e-6. Select the largest rate with at least half the predicted gain and at least 95% of batch 2 log ratios inside ±0.1. Stop if none qualifies or if less than 99% of the intended step survives float32 rounding at the selected rate, measured by projection onto the intended step.

The smaller-rate replay also rescores every successful response from frozen-sampler batches 2–16. Their arithmetic mean importance weight estimates the ratio of the updated policy's success probability to the sampler's on this prompt distribution. Its standard error groups the eight draws from each sampled puzzle together. The tables, per-response measurements, selection decision and timing are saved under `results/midway/replay/low/`.

### Continue from saved batches

The [research-log amendment](docs/research-log.md) selects 1.5e-7 after observing 98.9579% retention. All 16 batches were drawn from the frozen initial model. Each new trajectory starts at the pinned initial weights and calls the trainer's SGD update on the same 32 puzzles × 8 responses in each batch.

```bash
pilot=pilot-20261118T190958601132Z-b80c6ef23f1c
initial=initial-eval-20261118T181708561859Z-1b109c9b9a06
modal run --detach scripts/modal_countdown.py --stage saved-verify --pilot-attempt "$pilot"
modal run --detach scripts/modal_countdown.py --stage saved-train --pilot-attempt "$pilot" \
  --verification-attempt "$verified" --initial-attempt "$initial"
modal run --detach scripts/modal_countdown.py --stage saved-validation --pilot-attempt "$trained"
modal run --detach scripts/modal_countdown.py --stage midpoint --pilot-attempt "$trained"
```

Set `verified` and `trained` to the completed Volume attempt IDs returned by the first two commands. Verification replays Count at 0.001 and compares the 16 gradient norms and all 4,096 full-response log importance weights with the original pilot. Training compares Count, SNIS and Uncorrected at 1.5e-7 and 3e-7. The runs measure the probability of the literal first token `<` across the 128 validation prompts and estimate pass@1 at updates 4, 8 and 16 from the two saved initial-model validation pools. The importance-sampled estimate averages reward times the full-response probability ratio over the 2,048 responses. Effective sample size measures concentration of the weights.

Only Count at 1.5e-7 saves a step-16 checkpoint. Fresh validation uses seed 18, 128 puzzles and eight new responses per puzzle. The midpoint uses the same checkpoint and the eight-puzzle midpoint panel. Checkpoints, raw generated responses and score arrays stay on the Volume. Recover a completed attempt after a disconnect with `--recover-attempt` before considering a new job.

## Experiment conventions

For a prompt with binary rewards $r_i$, let $K=\sum_i r_i$, $W_i=\pi_\theta(y_i\mid x)/\nu(y_i\mid x)$ and $S_i=\nabla_\theta\log\pi_\theta(y_i\mid x)$. The two primary estimators are

$$g_{\mathrm{Count}}=\frac{\sum_i W_i r_i S_i}{K},\qquad
g_{\mathrm{SNIS}}=\frac{\sum_i W_i r_i S_i}{\sum_i W_i r_i}.$$

Groups with no successes contribute zero and remain in the batch average. Ratios use recorded sampler probabilities over the complete response; weights and denominators are detached. The [methods guide](docs/methods.md) defines every estimator, the fresh finite-group target, and the two distinct clipping operations.

## Guides

| Guide | Contents |
|---|---|
| [Data and response format](docs/data.md) | Verifier, splits, reserved panels and saved token records |
| [Methods](docs/methods.md) | Estimators, objective, gradient and optimizer conventions |
| [Toy experiments](docs/toy.md) | Exact calculation, numerical checks and figure captions |
| [Per-puzzle multiplier derivation](docs/multiplier-derivation.md) | Expected Count and Fresh updates and the solve-rate multiplier |
| [Midway gradient diagnostics](docs/diagnostics.md) | Historical collection and scoring procedure for the pilot checkpoint |
| [Mechanism study](docs/mechanism-study.md) | No drift, induced drift, controls, fitted scales and the discovery and confirmation panels |
| [Genuine-lag screen](docs/genuine-lag.md) | Drift and overlap gates for saved training checkpoints |
| [Registered full-model check](results/mechanism/full-model/confirmation/README.md), [all-batch extension](results/mechanism/full-model/extension/confirmation/README.md) and [error split](results/mechanism/full-model/extension/split/README.md) | Gradient replay, exploratory scale refit and the split between batch scatter and error of the average update |
| [Frozen lag-window study](results/lag-window/) | Countdown and sorting endpoints, paired comparisons and validation curves |
| [Training experiments](docs/matrix.md) | Tuning, matched seeds, final evaluation and budget |
| [Count tuning collapse at 3e-6](results/matrix/count-3e-6-collapse.md) | Update-by-update weights, gradient norms and decoded validation responses for tuning seed 17 |
| [Replicating Li et al.](docs/replication.md) | Initial 512-completion check on Modal or a Linux GPU host, plus the separate six-run training comparison |
| [Li et al. training protocol](docs/li-training.md) | Capped importance sampling with and without score centering |
| [Sources](docs/sources.md) | Dependencies, source revisions, licenses and related work |
| [Research log](docs/research-log.md) | Dated measurements and verification records |

## Code layout

| Location | Purpose |
|---|---|
| `src/maxrl/estimators.py`, `toy.py`, `toy_plots.py` | Shared coefficients, exact enumeration and figures |
| `src/maxrl/data.py`, `verifier.py`, `schema.py`, `solvability.py`, `audit_solvability.py` | Puzzles, rewards, response storage and solvability checks |
| `src/maxrl/config.py`, `prompts.py`, `model.py`, `rollout.py`, `train.py`, `evaluate.py`, `metrics.py` | Configuration, prompts, sampling, training, evaluation and metrics |
| `src/maxrl/diagnostics.py`, `gradient_metrics.py`, `full_gradients.py` | Saved-response gradient comparisons |
| `src/maxrl/replay.py`, `saved_trajectory.py`, `trajectory_probes.py`, `report_probes.py`, `midpoint_numbers.py`, `report_numbers.py` | Midway pilot replay, saved-batch diagnostics and reporting |
| `src/maxrl/matrix.py`, `compare.py`, `budget.py`, `report.py` | Experiment commands, analysis and cost reports |
| `src/maxrl/mechanism.py`, `mechanism_collect.py`, `mechanism_runner.py` | Mechanism-study estimators, shard collection and panel analysis |
| `src/maxrl/genuine_lag_collect.py`, `genuine_lag_screen.py` | Checkpoint sampling and discovery gates |
| `src/maxrl/full_model_vectors.py`, `full_model_panel.py`, `full_model_diagnostic.py` | Gradient replay, archived-score checks and registered batch comparisons |
| `src/maxrl/full_model_extension.py`, `full_model_extension_tiles.py`, `full_model_bootstrap.py`, `full_model_refit.py`, `full_model_refit_contrasts.py` | All-batch gradients, resampling and per-parameter-set scale refits |
| `src/maxrl/full_model_cost.py`, `full_model_parallel_cost.py` | Compute and storage cost projections |
| `configs/`, `tests/` | Experiment settings and CPU tests |
| `scripts/li_replication.py`, `li_evaluation_process.py`, `li_fa3_build.py`, `modal_li_initial.py`, `modal_li_training.py` | Li et al. initial evaluation, training and Modal setup |
| `scripts/modal_countdown.py`, `modal_matrix_store.py`, `modal_genuine_lag.py`, `modal_count_trajectory.py` | Matrix jobs, saved runs and genuine-lag collection |
| `scripts/modal_full_model.py`, `modal_full_model_batches.py`, `modal_full_model_extension.py`, `cancel_queued_full_model.py` | Full-model check and extension workers |
| `scripts/plot_poster_mechanism.py`, `poster_numbers.py`, `report_full_model.py`, `report_full_model_split.py` | Poster figures, tables and full-model reports |

The controlled training backend uses one device. Run outputs and gradient scratch should use a local disk with hard-link support. Copy completed artifacts to shared storage afterward. [Checkpoint and scratch space](docs/matrix.md#storage-and-scheduling)
