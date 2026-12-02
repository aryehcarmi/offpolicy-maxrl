# Mechanism study, columns 1 and 2

Question: on real Qwen gradients, does a per-puzzle correction to Count improve a stale update beyond what one global scale can do? Notation follows [methods](methods.md). Every choice below is fixed before the first response exists and must not change afterwards.

## Multiplier

With groups of $N=8$, let $a(p)=\sum_{j=0}^{7}(1-p)^j$, so $a(0)=8$ and $a(1)=1$. The expected Fresh update is $a(p_\text{new})\nabla p_\text{new}$ and the expected Count update on stale responses is $a(p_\text{old})\nabla p_\text{new}$, so

$$c_x=a(p_\text{new})/a(p_\text{old})$$

turns the second into the first (5% to 20% needs 0.62, 20% to 5% needs 1.62). `tests/test_mechanism.py` checks on the exact toy (`maxrl.toy`) that Count times the true $c_x$ equals Fresh's expected update in all 27 one-prompt grid cells, and in both two-prompt geometries with one multiplier per prompt.

## Model, panels and pools

- Model: the pinned untrained `Qwen/Qwen3-0.6B` at the revision in `configs/main.json`, float32, temperature 1, 377-token limit, sampled with `maxrl.rollout.sample_puzzle` and scored with `maxrl.diagnostics.score_rows` (final-RMSNorm gain score vectors and rescored log weights). The only difference from the trainer is 64 responses of a puzzle per generation batch instead of 8.
- Data: `python -m maxrl.data --out data --seed 623`, checked against `MANIFEST_SHA256` in `scripts/modal_countdown.py`. Panels are the existing 32 discovery and 32 confirmation puzzles, in manifest order.
- Pools, per puzzle, all from the untrained model:

| Pool | Draws | Use |
|---|---:|---|
| `old_rate` | 256 | estimates $p_\text{old}$ |
| `target_rate` | 256 | estimates $p_\text{new}$ |
| `candidate` | 512 | 64 groups of 8; group $b$ of every puzzle forms stale batch $b$ |
| `reference` | 512 | 64 fresh groups of 8; their mean update is the reference |

Total 98,304 responses. Groups are consecutive draws: group $b$ is draws $8b$ to $8b+7$.

## Seeds

| Choice | Value |
|---|---|
| Sampling stream for (panel, pool, puzzle) | `maxrl.rollout.stream_seed(62301, "mechanism", panel, pool, puzzle_id)` |
| $t_x$ assignment | seed 62302 |
| Retention masks | seed 62303 |
| `shuffled` permutations | seed 62304 |
| Bootstrap | seed 62305 |

Seeds 62302 to 62305 are expanded with the same SHA-256 derivation as `stream_seed` (`maxrl.mechanism.derived_seed`) using the labels listed in the code, into `numpy.random.default_rng`.

## Shards

One shard is one panel, one pool and 8 consecutive panel puzzles (chunk 0 is puzzles 1 to 8), so there are 32 shards, named like `discovery-old_rate-0`. A shard is written to a staging directory and published by one rename to `shards/<name>/`, holding `responses.jsonl`, `scores.npz` and `shard.json` (seeds, puzzle ids, checkpoint, prompt metadata, manifest digest, commit, GPU, elapsed times and file hashes). A shard that exists is never rewritten, so rerunning it does nothing.

`python -m maxrl.mechanism_runner --root runs/mechanism --manifest data/manifest.json <shards>` runs a list in order on one GPU machine, skips finished shards, retries a failed shard once, stops after a second failure, logs every attempt to `runner-log.jsonl`, and shuts the machine down at the end (`--no-shutdown` to keep it up). It refuses a working tree with uncommitted changes and writes `assignment.json` before any response.

## Column 1, no drift

Sampler and target are the same model, so every true multiplier is 1. Importance weights are exactly 1, so Count, SNIS and Uncorrected must be identical. The rescored log weights (rescored minus recorded log probability) are reported separately per pool as a numerical check.

## Column 2, induced drift

- $t_x\in\{1,1/2,1/4\}$ per puzzle, balanced within puzzle size (3 or 4 numbers) separately in each panel. Rule: within a size stratum, in panel order, the three levels are dealt in a seeded random order (cycled) and the dealt list is then shuffled across the stratum's puzzles. Level counts within a stratum differ by at most one.
- Each `old_rate` and `candidate` draw $i$ of puzzle $x$ is kept when $u_i<t_x$, with $u$ from the mask stream for (panel, pool, puzzle). A dropped draw is a failure. A kept success has importance weight $1/t_x$. `target_rate` and `reference` are used as sampled.
- The assignment is fully determined by the seed and the pinned manifest. `python -m maxrl.mechanism assignment --manifest data/manifest.json` prints it, and the runner freezes it to `runs/mechanism/assignment.json` before the first response. Analysis refuses shards whose assignment differs from that file.

**The $t_x$ table itself.** Output of `python -m maxrl.mechanism assignment --manifest data/manifest.json` on manifest `abdb27fb`, committed before any response.

```json
{
  "discovery": {
    "40-54-84=70": 0.5,
    "26-57-83-89=89": 0.5,
    "4-17-32-89=44": 1.0,
    "10-19-73-88=44": 0.5,
    "35-37-48-52=41": 0.5,
    "9-63-70-82=45": 1.0,
    "56-70-88=74": 1.0,
    "12-48-62=98": 0.25,
    "1-2-45=43": 1.0,
    "4-24-40-67=81": 0.5,
    "10-26-31-40=53": 0.25,
    "8-32-51-92=65": 0.25,
    "18-30-45=93": 1.0,
    "8-10-19-37=74": 1.0,
    "48-54-66-95=99": 1.0,
    "24-58-89-91=80": 1.0,
    "12-18-64=34": 0.5,
    "28-43-58-79=81": 0.25,
    "18-29-86=75": 1.0,
    "5-36-59=90": 0.5,
    "19-34-35-69=19": 1.0,
    "17-45-52=24": 0.25,
    "7-35-93=65": 0.25,
    "10-48-57=19": 0.5,
    "17-26-27-53=70": 0.5,
    "55-74-77=96": 0.25,
    "7-10-51-89=55": 0.25,
    "25-45-78=58": 1.0,
    "9-25-45-92=72": 0.25,
    "5-25-40=85": 0.25,
    "9-33-37-39=29": 0.25,
    "30-59-64-90=64": 0.5
  },
  "confirmation": {
    "4-47-88=25": 1.0,
    "16-17-46=46": 0.25,
    "3-32-42-70=72": 0.5,
    "1-45-59-68=82": 1.0,
    "19-31-42=92": 0.25,
    "14-25-77=66": 0.25,
    "14-20-68-77=100": 1.0,
    "17-19-32-74=78": 0.25,
    "24-30-32=12": 0.25,
    "6-33-35-40=43": 1.0,
    "4-91-93-95=93": 1.0,
    "4-33-41-67=65": 0.5,
    "5-28-75=42": 0.5,
    "36-43-79-89=17": 0.25,
    "26-43-57-87=99": 0.5,
    "43-45-50=48": 1.0,
    "3-27-54-89=62": 0.25,
    "20-20-92=93": 1.0,
    "6-50-53-56=28": 0.25,
    "24-38-83-90=86": 0.25,
    "43-56-74-77=16": 0.5,
    "20-22-37=39": 1.0,
    "6-13-68-92=43": 1.0,
    "45-67-94-98=80": 0.25,
    "6-31-35-58=34": 1.0,
    "9-66-72=58": 0.5,
    "2-8-20=36": 0.5,
    "26-54-76=48": 0.5,
    "64-64-90=91": 0.25,
    "8-52-57-69=56": 0.5,
    "49-57-96=88": 1.0,
    "6-8-69-73=56": 0.5
  }
}
```

## Analysis

Per panel and column (`python -m maxrl.mechanism analyze`):

1. Per-puzzle contributions. For each stale batch, each puzzle's Count, SNIS and Uncorrected group update ($\frac1K\sum_{\text{success}}\lambda_iS_i$, zero when $K=0$), kept before averaging over the 32 puzzles. The reference is each puzzle's Fresh group update on `reference`, averaged over puzzles and then over its 64 groups.
2. Rates. $\hat p_\text{old}$ and $\hat p_\text{new}$ are the success fractions of `old_rate` (after the column's mask) and `target_rate`. Estimated multiplier $\hat c_x=a(\hat p_\text{new})/a(\hat p_\text{old})$.
3. Methods, each a batch update averaged over puzzles:
   - `count`, `snis`, `uncorrected`
   - `assigned`: Count with each puzzle's contribution times $\hat c_x$
   - `shuffled`: puzzle $x$ gets $\hat c_{\pi_k(x)}$ for 20 fixed permutations $\pi_k$ of the 32 panel positions. The same positional permutations are used in both panels. Losses are averaged over permutations, never gradients.
   - `difficulty`: Count times $a(\min(1,r\hat p_\text{old}))/a(\hat p_\text{old})$, with $r$ per column equal to the discovery panel's total `target_rate` successes over its total `old_rate` successes (after the mask)
   - `known_t` (column 2 only, a benchmark, not a candidate): Count times $a(p)/a(t_xp)$, $p$ the success fraction over unmasked `old_rate` and `target_rate` together (512 draws)
4. Scale. One $s\ge0$ per method and column, fit on discovery: $s=\max(0,\sum_b\langle g_b,R\rangle/\sum_b\|g_b\|^2)$, which minimizes $\frac1B\sum_b\|sg_b-R\|^2$, and $s=0$ when every $g_b$ is zero. For `shuffled` the sums also run over the 20 permutations. Every $s$ and $r$ is frozen (`frozen.json`) for confirmation. Unscaled results ($s=1$) are reported too.
5. Outcomes:
   - Batch error $\frac1B\sum_b\|sg_b-R\|^2$. Primary differences: scaled `count` minus `assigned`, and scaled `shuffled` minus `assigned`. Positive favors the assigned correction.
   - Error of the mean update: even batches $b=0,2,\dots,62$ and odd batches $b=1,\dots,63$, separately for candidate and reference. $e_h=s\,\text{mean}_h(g)-\text{mean}_h(\text{reference})$, report $\langle e_\text{even},e_\text{odd}\rangle$, not clipped. For `shuffled`, the inner product is averaged over permutations. The same two differences are reported for this outcome.
6. Uncertainty. 1,000 bootstrap replicates. Candidate batches and reference batches are resampled independently, each within its even and odd halves (32 from 32 with replacement), with the same draws for every method. Each rate pool is resampled within puzzle (256 from 256 draws, carrying each draw's mask), so the multipliers vary. Scalars and $r$ stay fixed. 95% percentile intervals, conditional on the panel and the untrained checkpoint. A leave-one-puzzle-out table gives the two primary differences (both outcomes, scaled) with one puzzle dropped from candidates and reference, scalars and the other puzzles' multipliers fixed.
7. Checks that must hold, or analysis stops: in column 1, Count, SNIS and Uncorrected contributions are identical (relative gap at most 1e-12, exact equality reported). In column 2, SNIS equals Uncorrected for every group, and each puzzle's Count contribution is $1/t_x$ times its Uncorrected contribution, to a relative 1e-12.

Confirmation analysis requires `--frozen` from discovery and `--predictions` pointing at a committed, unmodified `predictions.md`, and records its hash and commit.

## Interpretations of the spec

- The batch-error reference $R$ is the mean over all 64 reference batches. In the bootstrap, $R$ is the mean of the resampled reference batches.
- The even/odd halves are kept in the bootstrap by resampling within each half, so a resampled batch never appears in both halves.
- Dropping a puzzle in the leave-one-out table also drops it from the reference and renormalizes by 31.
- For `known_t`, the $p$ that enters $a(t_xp)$ uses the unmasked draws, as written. Its scalar is fit like any other method.
- $\hat c_x$ is always finite, since $a(p)\ge1$.
