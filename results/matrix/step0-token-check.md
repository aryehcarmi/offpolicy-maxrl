# Step-0 validation response check

Fresh-103 and Uncorrected-103 produced identical response tokens on 125 of 1,024 paired draws. Count-105 and SNIS-105 produced identical tokens on 128 of 1,024. Both comparisons use the saved step-0 validation responses from 128 puzzles with eight draws apiece.

| Recorded measurement | Fresh-103 / Uncorrected-103 | Count-105 / SNIS-105 |
|---|---:|---:|
| Identical token sequences | 125 | 128 |
| Different token sequences | 899 | 896 |
| First difference at token 1 | 548 | 526 |
| First difference at tokens 2–8 | 252 | 281 |
| First difference at tokens 9–32 | 90 | 86 |
| First difference at tokens 33–64 | 3 | 0 |
| First difference at tokens 65–128 | 3 | 2 |
| First difference at tokens 129–256 | 2 | 0 |
| First difference at tokens 257–377 | 1 | 1 |
| Latest first difference | token 276 | token 351 |
| Left-only / right-only successes | 68 / 50 | 62 / 63 |
| Total successes (left / right) | 95 / 77 | 94 / 95 |

Pairs were matched by validation puzzle ID and draw index 0–7. All paired prompt token IDs, per-puzzle sampling seeds and initial checkpoint identities matched. Each sequence includes the sampled EOS when present. Positions count generated tokens from 1.

## Recorded probabilities before divergence

Among differing seed-103 responses, 351 pairs shared at least one token before diverging. Of their 3,578 common-prefix positions, one had exactly equal recorded sampler log probabilities. The median absolute difference was 2.96 × 10⁻⁸ and the maximum was 6.69 × 10⁻⁵. At seed 105, 370 differing pairs had a nonempty prefix. Their 3,068 common-prefix positions all had different recorded log probabilities, with median absolute difference 2.40 × 10⁻⁸ and maximum 6.61 × 10⁻⁵. These statistics use the natural log probability of the token actually drawn.

For example, on puzzle `5-6-16-18=33`, seed-103 draw 3 first differed at token 5. Token 4 was ID 23606 in both runs, with log probabilities −0.0003122610355589941 for Fresh and −0.00031226605694456257 for Uncorrected. On the same puzzle, seed-105 draw 0 first differed at token 351. Token 350 was ID 14085 in both runs, with log probabilities −0.00018153372239190183 for Count and −0.00018153275062925153 for SNIS.

The compressed JSON Lines file holds one record for each of the 2,048 pairs. Each record identifies the first differing position and both token IDs, lists the common tokens and their complete recorded log probabilities under each run, and gives both rewards. A null position denotes an identical sequence, for which the prefix covers the whole response. A difference at token 1 has an empty prefix. [Paired token records](step0-token-pairs.jsonl.gz)

## Run provenance

The training configuration and launch record agreed on each seed. The validation stream is `stream_seed(training_seed, "validation", 0)`. The generator then derived and recorded a stream for each puzzle. Every row used `Qwen/Qwen3-0.6B` at revision `c1899de289a04d12100db370d81485cdf75e47ca`, prompt `li-countdown-v1` with SHA-256 `4f5d43804538532d4534aae9d1b9df74f95b2b64605bff1092c93c066e9a17da`, and manifest SHA-256 `abdb27fbeeefdae2c9f6cce441811af401e07937f9b6bd4693f8a5cabb556186`.

All four workers recorded Python 3.12.3, PyTorch 2.8.0+cu128, CUDA 12.8, Transformers 4.57.1, NumPy 2.2.6, and Linux 4.19.0-gvisor x86_64 with glibc 2.36. All used float32, generation batch 8, score batch 1, and repository commit `997314d180b24fc12c14236e2107175162cb3510`. Both comparisons cross recorded GPU models. These data leave the cause of the divergence unresolved.

| Run | Seed | Validation stream | Recorded GPU | Workspace | Attempt |
|---|---:|---:|---|---|---|
| Fresh | 103 | 1665033355883694996 | NVIDIA A10G | acarmi | `matrix-20261129T140031445767Z-2beb237ce6cd` |
| Uncorrected | 103 | 1665033355883694996 | NVIDIA A10 | acarmi | `matrix-20261129T140039386041Z-085616ec1ad0` |
| Count | 105 | 1338743771523500767 | NVIDIA A10 | aryehcarmi | `matrix-20261129T140455338370Z-63ba6a2a77b6` |
| SNIS | 105 | 1338743771523500767 | NVIDIA A10G | aryehcarmi | `matrix-20261129T140514329725Z-d5c6d7e93b8a` |

The source files are `<attempt>/attempt.json`, `<attempt>/output/run.json` and `<attempt>/output/responses/validation-000000.jsonl` on Volume `countdown-maxrl` in the indicated workspace. Both output files matched the SHA-256 in each attempt inventory. The SHA-256 values of the four validation response shards, in table order, are:

```text
c823549ca44ce0504bc880dce8f308c0867d420ed1b25692ce00ddc210c18e0b
01f48ebb248de49dd0e3cdbf662b55cfe8d65ee03c722b0c82de6e0ad9192629
a67c8d7fa6ee5e6a746364b84f72109fd7f3cb3ac07ec778bd2a5b3ed6d6f69b
0086c012f21eca22e3c1e4b2321e0ad297c564c267493822fdf51503f90ad1b2
```

## All 16 main runs at step 0

The worker-reported GPU name agreed between the launch record and the training record on every run. The table uses the device name reported by the worker. The launcher classified all 16 devices as A10. Correct responses were counted directly from the step-0 validation shards and agreed with the recorded pass@1 numerators. [Matrix metrics](metrics.csv)

| Seed | Method | Recorded GPU | Correct / 1,024 | Volume workspace | Attempt |
| ---: | --- | --- | ---: | --- | --- |
| 101 | Fresh | NVIDIA A10 | 98 | acarmi | `matrix-20261129T140026580790Z-5218129e03f4` |
| 101 | Count | NVIDIA A10 | 98 | aryehcarmi | `matrix-20261129T140441362018Z-35f59ab55ba8` |
| 101 | SNIS | NVIDIA A10 | 98 | aryehcarmi | `matrix-20261129T140459071177Z-7e69272f9434` |
| 101 | Uncorrected | NVIDIA A10 | 98 | acarmi | `matrix-20261129T140034027337Z-7c0cab072b94` |
| 102 | Fresh | NVIDIA A10 | 93 | acarmi | `matrix-20261129T140028709863Z-6d40c7b79415` |
| 102 | Count | NVIDIA A10 | 93 | aryehcarmi | `matrix-20261129T140444730503Z-f991b6764c00` |
| 102 | SNIS | NVIDIA A10 | 93 | aryehcarmi | `matrix-20261129T140502547620Z-9f4beef4cb3c` |
| 102 | Uncorrected | NVIDIA A10 | 93 | acarmi | `matrix-20261129T140036896880Z-0b9bdf29c90c` |
| 103 | Fresh | NVIDIA A10G | 95 | acarmi | `matrix-20261129T140031445767Z-2beb237ce6cd` |
| 103 | Count | NVIDIA A10 | 77 | aryehcarmi | `matrix-20261129T140448159074Z-203804a33d20` |
| 103 | SNIS | NVIDIA A10 | 77 | aryehcarmi | `matrix-20261129T140506344866Z-84c10115d485` |
| 103 | Uncorrected | NVIDIA A10 | 77 | acarmi | `matrix-20261129T140039386041Z-085616ec1ad0` |
| 104 | Count | NVIDIA A10 | 79 | aryehcarmi | `matrix-20261129T140451712943Z-b792eb77f1c4` |
| 104 | SNIS | NVIDIA A10 | 79 | aryehcarmi | `matrix-20261129T140510318158Z-eea39720872c` |
| 105 | Count | NVIDIA A10 | 94 | aryehcarmi | `matrix-20261129T140455338370Z-63ba6a2a77b6` |
| 105 | SNIS | NVIDIA A10G | 95 | aryehcarmi | `matrix-20261129T140514329725Z-d5c6d7e93b8a` |

Each comparison below aligns all 1,024 draws by validation puzzle ID and within-puzzle draw index. A match requires the complete generated token sequence, including any sampled EOS, to agree. Each run used the same pinned initial checkpoint, prompt, software versions and numerical runtime listed above. All aligned draws shared prompt tokens and per-puzzle sampling seeds. All 16 run records and all 16 validation response shards matched the SHA-256 values in their respective attempt inventories.

All 16 within-seed pairs with the same reported GPU name (A10 / A10) matched on all 1,024 draws. All four A10 / A10G pairs included differing sequences. Across the 20 run pairs, 16,887 of 20,480 paired sequences matched and 3,593 differed. The three seed-103 cross-device comparisons reuse the same Fresh run and three A10 runs with identical responses.

Only Fresh-103 and SNIS-105 recorded an A10G, so the matrix contains no same-seed A10G / A10G comparison. The frozen design has one run per method and seed, with only Count and SNIS at seeds 104 and 105. A repeat of the same method and seed on both device types is unavailable. The observed association with the recorded GPU name leaves its causal role unresolved. [Frozen run assignments](frozen.json)

| Seed | Run pair | Recorded GPU names | Identical token sequences | Different token sequences |
| ---: | --- | --- | ---: | ---: |
| 101 | Fresh / Count | A10 / A10 | 1,024 | 0 |
| 101 | Fresh / SNIS | A10 / A10 | 1,024 | 0 |
| 101 | Fresh / Uncorrected | A10 / A10 | 1,024 | 0 |
| 101 | Count / SNIS | A10 / A10 | 1,024 | 0 |
| 101 | Count / Uncorrected | A10 / A10 | 1,024 | 0 |
| 101 | SNIS / Uncorrected | A10 / A10 | 1,024 | 0 |
| 102 | Fresh / Count | A10 / A10 | 1,024 | 0 |
| 102 | Fresh / SNIS | A10 / A10 | 1,024 | 0 |
| 102 | Fresh / Uncorrected | A10 / A10 | 1,024 | 0 |
| 102 | Count / SNIS | A10 / A10 | 1,024 | 0 |
| 102 | Count / Uncorrected | A10 / A10 | 1,024 | 0 |
| 102 | SNIS / Uncorrected | A10 / A10 | 1,024 | 0 |
| 103 | Fresh / Count | A10G / A10 | 125 | 899 |
| 103 | Fresh / SNIS | A10G / A10 | 125 | 899 |
| 103 | Fresh / Uncorrected | A10G / A10 | 125 | 899 |
| 103 | Count / SNIS | A10 / A10 | 1,024 | 0 |
| 103 | Count / Uncorrected | A10 / A10 | 1,024 | 0 |
| 103 | SNIS / Uncorrected | A10 / A10 | 1,024 | 0 |
| 104 | Count / SNIS | A10 / A10 | 1,024 | 0 |
| 105 | Count / SNIS | A10 / A10G | 128 | 896 |
