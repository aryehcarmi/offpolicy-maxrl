# Sampler age, learning rate, and weight capping

**added Dec 10, exploratory**

## Rebuild the published tables

From the repository root, use Python 3.11 or 3.12. The readout uses the standard library and runs entirely on CPU.

```sh
python tools/dec10_followup/readout.py --out /tmp/dec10-tables
```

The default output directory is `results/lag-window-dec10-exploratory/report/`. The two input directories are the December 10 release and the original `results/lag-window/` release, which supplies the frozen comparators. To compare a separate output directory with the published files, run

```sh
for file in /tmp/dec10-tables/*; do
  cmp "$file" "results/lag-window-dec10-exploratory/report/${file##*/}" || exit 1
done
```

| Rebuilt outputs under `report/` | Inputs and calculation |
| --- | --- |
| `priority-1.csv`, `priority-3.csv`, `priority-4.csv`, `priority-5.csv`, `seed-level-endpoints.csv` | Released training and scoring receipts, seed-matched frozen baselines and controls from the follow-up experiments. Each five-seed comparison uses the t interval over paired seed differences. |
| `priority-2.csv`, `attempts.csv` | Registered candidate-generation slots, stored statuses, durations and cost estimates from the attempt records. |
| `sorting-validation-by-update.csv`, `sorting-confirmations-by-seed.csv` | Per-puzzle exact solve probabilities, with pass@8 equal to the mean of (1-(1-p)^8) across puzzles. Validation spans the recorded checkpoints. Confirmation covers the untouched panel and all six validation relabelings. Publication retains the source evaluator’s float representation after checking the independently calculated score. |
| `final-confirmation-endpoints.csv`, `final-confirmation-comparisons.csv`, `countdown-confirmation-by-seed.csv` | Individual draw outcomes for 256 untouched puzzles, 16 draws per puzzle, three methods and five seeds. Each pass@8 is the probability that an eight-draw subset of those 16 contains a success. The readout checks each puzzle against its exported test row, then checks the aggregate against the worker and attempt receipts. A two-sided paired t interval over five seeds gives the two planned pass@1 contrasts. |
| `configurations.json`, `decisions.json` | Reapply the original ranking and confirmation rules to the registered slots, seed-17 tuning references, frozen baselines and linked scores. |

Three CSVs are source evidence. The original `runs.csv` records registration and final slot status. The compact `report/confirmation-draw-outcomes.csv` holds all 61,440 draw outcomes and provides the observation-level input to the Countdown confirmation. The archived `report/raw-export-coverage.csv` records what the collection process found, including external run directories and its original collection index. Its path and presence fields describe the original collection. The top-level `decisions.json` records the live study decisions separately from the recomputed `report/decisions.json`.

## Experiment source

The `experiment/` tree retains the launch and scheduling code, candidate generation, training, evaluation, recovery and original live readout. `sorting/sort_worker.py` implements the own-rate exact multiplier and periodic sampler refresh. `replay/worker.py` implements the three Countdown replay rules. The recovery directories retain the versions actually used to finish missing batches and to validate or score retained checkpoints. `score_recovery/saved_test_batches.py` checks draw order, checkpoint identity and hashes before continuing an interrupted evaluation.

The archived launchers retain the two Modal workspace names, `acarmi` and `aryehcarmi`. The secondary workspace uses the configurable local profile alias `profile-secondary`. To inspect the exact directory structure with all scientific reference inputs alongside their consumers, provide a new destination directory.

```sh
python tools/dec10_followup/stage_experiment.py /tmp/dec10-experiment-code
```

This copies the historical source and materializes the 15 references stored once with the results. The original rate gates, deadlines, spend caps, worker hashes and candidate schedule are visible in the staged tree. Its launchers expect a separate runtime artifact directory, Modal profiles, mounted study volumes and model weights. Rerunning Countdown training also requires the actual fork checkpoints, archived response banks and original split inputs. The repository contains the data needed to recompute the published scores. Training depended on those external inputs.
