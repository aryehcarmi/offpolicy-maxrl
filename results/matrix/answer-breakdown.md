# Answer format, cutoff and accuracy on the held-out test panel

The 16 final checkpoints and the untrained baseline each generated 4,096 responses on the same 256 puzzles (16 per puzzle), totaling 69,632 saved responses. Each outcome is the mean count per 4,096-response run, followed by the mean percentage. Each run contributes equally to counts, percentages and lengths. For accuracy among complete answers, we compute the fraction within each run before taking the mean. The untrained checkpoint was evaluated once with sampling seed 101. [Per-run counts and response-file hashes](answer-breakdown.csv) · [Frozen test counts by seed](final-test-by-seed.csv) · [Untrained baseline](untrained-test-baseline.json)

## Accuracy, answer completion and response length

| Measure | Untrained | Fresh | Uncorrected | Count | SNIS |
|---|---:|---:|---:|---:|---:|
| Training seeds | — | 101, 102, 103 | 101, 102, 103 | 101, 102, 103, 104, 105 | 101, 102, 103, 104, 105 |
| Independent evaluations | 1 | 3 | 3 | 5 | 5 |
| Test responses across all runs | 4,096 | 12,288 | 12,288 | 20,480 | 20,480 |
| Strictly correct, all responses | 481 (11.74%) | 1,931.3 (47.15%) | 1,129.0 (27.56%) | 1,216.0 (29.69%) | 1,161.4 (28.35%) |
| Complete answer format, all responses | 2,615 (63.84%) | 2,100.0 (51.27%) | 2,498.3 (60.99%) | 2,183.6 (53.31%) | 2,575.0 (62.87%) |
| Cut off, all responses | 723 (17.65%) | 1,980.0 (48.34%) | 1,459.0 (35.62%) | 1,758.2 (42.92%) | 1,405.8 (34.32%) |
| Strictly correct, among complete answers | 481 (18.39%) | 1,931.3 (91.99%) | 1,129.0 (45.48%) | 1,216.0 (55.69%) | 1,161.4 (45.59%) |
| Mean generated length (tokens per response) | 165.70 | 269.89 | 247.89 | 273.61 | 237.63 |

## Answer format by stop reason

Each response occupies one cell. The unrounded mean cell counts sum to 4,096 for each method. Percentages use all responses within each run.

| Measure | Untrained | Fresh | Uncorrected | Count | SNIS |
|---|---:|---:|---:|---:|---:|
| Complete answer · cut off | 1 (0.02%) | 1.3 (0.03%) | 2.7 (0.07%) | 4.6 (0.11%) | 5.0 (0.12%) |
| Complete answer · sampled EOS | 2,614 (63.82%) | 2,098.7 (51.24%) | 2,495.7 (60.93%) | 2,179.0 (53.20%) | 2,570.0 (62.74%) |
| Incomplete answer · cut off | 722 (17.63%) | 1,978.7 (48.31%) | 1,456.3 (35.56%) | 1,753.6 (42.81%) | 1,400.8 (34.20%) |
| Incomplete answer · sampled EOS | 759 (18.53%) | 17.3 (0.42%) | 141.3 (3.45%) | 158.8 (3.88%) | 120.2 (2.93%) |

## How the responses were counted

**Strictly correct** means the original saved binary reward was 1. The verifier requires a complete final answer, an allowed arithmetic expression of at most 256 characters, integer literals matching the given numbers with multiplicity, and an exact rational result equal to the target. Every saved success met the complete-answer format rule. [Controlled verifier](../../src/maxrl/verifier.py)

**Complete answer format** means the decoded completion contains exactly one literal `<answer>` and one literal `</answer>`, in order, with no angle brackets between them and only whitespace after the closing tag. This count includes malformed arithmetic and wrong numerical answers when their tags meet the format rule. Decoding uses the response-mask tokens and skips special tokens. [Controlled verifier](../../src/maxrl/verifier.py) · [Rollout and decoding](../../src/maxrl/rollout.py)

**Cut off** means the saved response contains no sampled end-of-sequence (EOS) token. The audit checked the saved EOS mask against token IDs 151643 and 151645 in the pinned generation configuration. Every response without EOS reached the 377-token cap. A sampled EOS on token 377 counts as an EOS stop. Length counts generated tokens selected by the response mask, including a sampled EOS and excluding padding. [Rollout termination](../../src/maxrl/rollout.py) · [Saved token masks](../../src/maxrl/schema.py)

The evaluation and tokenizer used Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`. The controlled prompt was `li-countdown-v1` and the seed-623 test panel came from manifest SHA-256 `abdb27fbeeefdae2c9f6cce441811af401e07937f9b6bd4693f8a5cabb556186`. The per-run CSV identifies each original test response file by workspace, Volume path, checkpoint and SHA-256. Fresh and Uncorrected test files came from the acarmi matrix Volume, and Count and SNIS files from aryehcarmi. The untrained test file was saved separately in acarmi under `genuine-lag/descriptive-baseline/untrained-test-seed-101`. [Frozen configuration](frozen.json) · [Test evaluation code](../../src/maxrl/evaluate.py) · [Per-run sources](answer-breakdown.csv)
