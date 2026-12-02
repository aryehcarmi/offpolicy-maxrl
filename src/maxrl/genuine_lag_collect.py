"""Collect one immutable eight-puzzle shard from a specified matrix trajectory."""

import argparse
from dataclasses import asdict, dataclass
from itertools import islice
import json
from pathlib import Path
import time

import numpy as np

from .data import digest, load_panel
from .diagnostics import score_rows, staged_directory
from .mechanism import MAX_NEW_TOKENS, PANELS, POOLS, PUZZLES_PER_SHARD, SAMPLING_MICROBATCH
from .mechanism_collect import CHUNKS, REPO, pinned_manifest_sha256
from .prompts import prompt_metadata

SAMPLE_SEED = 62311
SCREEN_DRAWS = 256
OLD_STEPS = (0, 48, 60, 63)


@dataclass(frozen=True)
class Shard:
    stage: str
    trajectory: str
    panel: str
    sampler_step: int
    pool: str
    chunk: int

    def __post_init__(self):
        if self.panel not in PANELS or self.trajectory not in ('fresh', 'count'):
            raise ValueError("unknown panel or trajectory")
        if self.sampler_step not in (*OLD_STEPS, 64) or self.chunk not in range(CHUNKS):
            raise ValueError("unknown sampler step or puzzle chunk")
        if self.trajectory == 'count' and self.sampler_step not in (0, 64):
            raise ValueError("Count trajectory uses the untrained sampler and step-64 target")
        if self.stage in ('screen', 'fallback'):
            trajectory = 'fresh' if self.stage == 'screen' else 'count'
            if self.panel != 'discovery' or self.trajectory != trajectory or self.pool != 'screen':
                raise ValueError("screen requires discovery and its specified trajectory")
        elif self.stage == 'full' and self.pool in POOLS:
            if (self.pool in ('reference', 'target_rate')) != (self.sampler_step == 64):
                raise ValueError("full pool does not match the sampler step")
        else:
            raise ValueError("unknown stage or pool")

    @property
    def path(self):
        return Path(self.stage, self.trajectory, self.panel, f'step-{self.sampler_step:06d}',
                    self.pool, f'chunk-{self.chunk}')

    @property
    def draws(self):
        return SCREEN_DRAWS if self.pool == 'screen' else POOLS[self.pool]

    def seed(self, puzzle_id):
        from .rollout import stream_seed
        return stream_seed(SAMPLE_SEED, 'genuine-lag', self.stage, self.panel,
                           self.sampler_step, self.pool, puzzle_id)

    @property
    def reuse(self):
        return self.stage == 'fallback' and self.sampler_step == 0


def _check_files(directory, record):
    for name in ('responses.jsonl', 'scores.npz'):
        if digest(directory / name) != record['sha256'][name]:
            raise ValueError(f"corrupt shard file {directory / name}")


def _read_reuse(directory, shard, puzzles, manifest_sha, sampler_id):
    from .schema import read_responses
    source = Shard('screen', 'fresh', 'discovery', 0, 'screen', shard.chunk)
    record = json.loads((directory / 'shard.json').read_text())
    expected = {**asdict(source), 'puzzle_ids': [p.puzzle_id for p in puzzles],
                'manifest_sha256': manifest_sha, 'sampler_checkpoint_id': sampler_id,
                'prompt': prompt_metadata(), 'draws_per_puzzle': shard.draws,
                'seeds': {p.puzzle_id: source.seed(p.puzzle_id) for p in puzzles}}
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("wrong untrained screening shard for Count trajectory")
    _check_files(directory, record)
    return read_responses(directory / 'responses.jsonl'), record


def screen_log_weights(target, rows, self_check):
    """Replay with the same single-row teacher forcing and FP64 sum as score_rows."""
    import torch
    from .model import sequence_logprobs
    weights = np.empty(len(rows), dtype=np.float64)
    target.eval()
    with torch.no_grad():
        for i, row in enumerate(rows):
            value = sequence_logprobs(target, [row])[0].item()
            weights[i] = value - np.dot(np.asarray(row.sampler_logprobs, dtype=np.float64),
                                        row.response_mask)
            if not np.isfinite(weights[i]):
                raise FloatingPointError(f"nonfinite log weight on {row.sample_id}")
            if self_check and abs(weights[i]) > 0.01:
                raise ValueError(f"self-rescore gate: {row.sample_id} log_weight={weights[i]:.12g}")
    return weights


def collect(root, shard, *, manifest, expected_manifest_sha256, sampler, target, tokenizer,
            sampler_id, target_id, gpu, commit, reuse_screen_shard=None):
    """The caller resolves and verifies the checkpoints before supplying model objects."""
    from .rollout import sample_puzzle
    dest = Path(root) / shard.path
    manifest = Path(manifest)
    manifest_sha = digest(manifest)
    if manifest_sha != expected_manifest_sha256:
        raise ValueError("manifest digest differs from the pinned split")
    if shard.reuse != (reuse_screen_shard is not None):
        raise ValueError("only the fallback untrained shard must reuse screening responses")
    puzzles = load_panel(manifest, shard.panel)
    if len(puzzles) != PUZZLES_PER_SHARD * CHUNKS:
        raise ValueError("wrong panel length")
    start = shard.chunk * PUZZLES_PER_SHARD
    puzzles = puzzles[start:start + PUZZLES_PER_SHARD]
    if len({p.puzzle_id for p in puzzles}) != PUZZLES_PER_SHARD:
        raise ValueError("duplicate puzzle IDs")
    seeds = {p.puzzle_id: shard.seed(p.puzzle_id) for p in puzzles}
    pool_id = f'{sampler_id}/genuine-lag/{shard.stage}/{shard.trajectory}/{shard.panel}/{shard.pool}'
    source_rows = None
    source_digest = None
    if shard.reuse:
        source_rows, source = _read_reuse(Path(reuse_screen_shard), shard, puzzles,
                                          manifest_sha, sampler_id)
        seeds, pool_id = source['seeds'], source['pool_id']
        source_digest = source['sha256']['responses.jsonl']
    identity = {**asdict(shard), 'version': 1, 'training_seed': 101 if shard.panel == 'discovery' else 102,
                'target_step': 64, 'sample_seed': SAMPLE_SEED, 'pool_id': pool_id,
                'seeds': seeds, 'sampler_checkpoint_id': sampler_id, 'target_checkpoint_id': target_id,
                'manifest_sha256': manifest_sha, 'prompt': prompt_metadata(), 'dtype': 'float32',
                'temperature': 1, 'max_new_tokens': MAX_NEW_TOKENS,
                'generation_microbatch': SAMPLING_MICROBATCH, 'draws_per_puzzle': shard.draws,
                'puzzle_ids': [p.puzzle_id for p in puzzles], 'puzzles': [asdict(p) for p in puzzles],
                'reused_response_sha256': source_digest}
    if dest.exists():
        record = json.loads((dest / 'shard.json').read_text())
        if any(record.get(k) != v for k, v in identity.items()):
            raise ValueError(f"existing shard has different inputs: {dest}")
        _check_files(dest, record)
        return None

    started = time.monotonic()
    sampling_seconds = scoring_seconds = 0.
    rewards, weights, vectors = [], [], []
    with staged_directory(dest) as staging:
        if source_rows is None:
            print(f'Starting sampling for {shard.path}', flush=True)
        with (staging / 'responses.jsonl').open('w', encoding='utf-8') as stream:
            for puzzle in puzzles:
                t = time.monotonic()
                seed = seeds[puzzle.puzzle_id]
                if source_rows is None:
                    rows = sample_puzzle(sampler, tokenizer, puzzle, shard.draws, checkpoint_id=sampler_id,
                                         pool=pool_id, seed=seed, microbatch=SAMPLING_MICROBATCH,
                                         max_new_tokens=MAX_NEW_TOKENS)
                    sampling_seconds += time.monotonic() - t
                else:
                    rows = list(islice(source_rows, shard.draws))
                if len(rows) != shard.draws:
                    raise ValueError("wrong response count")
                for draw, row in enumerate(rows):
                    if (row.checkpoint_id != sampler_id or row.pool != pool_id or
                            row.puzzle_id != puzzle.puzzle_id or
                            row.sample_id != f'{pool_id}/{puzzle.puzzle_id}/{seed}/{draw}'):
                        raise ValueError("wrong response identity or draw order")
                    stream.write(json.dumps(vars(row), allow_nan=False, separators=(',', ':')) + '\n')
                rewards.append(np.array([r.reward for r in rows], dtype=np.uint8))
                t = time.monotonic()
                if shard.pool == 'screen':
                    weights.append(screen_log_weights(target, rows, self_check=shard.sampler_step == 64))
                elif shard.pool in ('candidate', 'reference'):
                    score, log_w = score_rows(target, rows)
                    vectors.append(score)
                    weights.append(log_w)
                scoring_seconds += time.monotonic() - t
            if source_rows is not None and next(source_rows, None) is not None:
                raise ValueError("unexpected extra screening responses")
        arrays = {'rewards': np.stack(rewards)}
        if weights:
            arrays['log_weights'] = np.stack(weights)
        if vectors:
            arrays['scores'] = np.stack(vectors)
        np.savez(staging / 'scores.npz', **arrays)
        hashes = {name: digest(staging / name) for name in ('responses.jsonl', 'scores.npz')}
        if source_digest is not None and hashes['responses.jsonl'] != source_digest:
            raise ValueError("fallback responses differ from original bytes")
        record = {**identity, 'commit': commit, 'gpu': gpu, 'sha256': hashes,
                  'elapsed_seconds': {'sampling': sampling_seconds, 'scoring': scoring_seconds,
                                      'total': time.monotonic() - started}}
        (staging / 'shard.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    return record


def main():
    import torch
    from .config import load_config
    from .model import checkpoint_id, load_policy
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'manifest', 'target-checkpoint'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--stage', choices=('screen', 'fallback', 'full'), required=True)
    parser.add_argument('--trajectory', choices=('fresh', 'count'), required=True)
    parser.add_argument('--panel', choices=PANELS, required=True)
    parser.add_argument('--pool', choices=('screen', *POOLS), required=True)
    parser.add_argument('--sampler-step', type=int, required=True)
    parser.add_argument('--chunk', type=int, required=True)
    parser.add_argument('--sampler-checkpoint', type=Path)
    parser.add_argument('--reuse-screen-shard', type=Path)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    shard = Shard(args.stage, args.trajectory, args.panel, args.sampler_step, args.pool, args.chunk)
    if (args.sampler_checkpoint is not None) != (shard.sampler_step not in (0, 64)):
        parser.error('supply a local sampler checkpoint for steps 48, 60 or 63 only')
    if (args.reuse_screen_shard is not None) != shard.reuse:
        parser.error('fallback step 0 requires the original untrained screen shard')
    expected_manifest = pinned_manifest_sha256()
    if digest(args.manifest) != expected_manifest:
        raise ValueError("manifest digest differs from the pinned split")
    target_id = checkpoint_id(args.target_checkpoint)
    if not target_id.endswith('/step-000064'):
        raise ValueError("target must be the step-64 matrix checkpoint")
    target = None
    if shard.sampler_step == 64 or shard.pool not in ('old_rate', 'target_rate'):
        target, tokenizer = load_policy(args.target_checkpoint)
    if shard.sampler_step == 64:
        sampler_id, sampler = target_id, target
    elif shard.sampler_step == 0:
        cfg = load_config(REPO / 'configs/main.json')
        sampler_id = checkpoint_id(cfg.model, cfg.revision)
        sampler = None
        if not shard.reuse:
            sampler, tokenizer = load_policy(cfg.model, revision=cfg.revision)
    else:
        sampler_id = checkpoint_id(args.sampler_checkpoint)
        if sampler_id != f"{target_id.rsplit('/', 1)[0]}/step-{shard.sampler_step:06d}":
            raise ValueError("sampler step and trajectory must match the target")
        sampler, tokenizer = load_policy(args.sampler_checkpoint)
    record = collect(args.root, shard, manifest=args.manifest, expected_manifest_sha256=expected_manifest,
                     sampler=sampler, target=target, tokenizer=tokenizer, sampler_id=sampler_id,
                     target_id=target_id, commit=args.commit, gpu=torch.cuda.get_device_name(),
                     reuse_screen_shard=args.reuse_screen_shard)
    print(f"{'Published' if record else 'Verified existing'} {shard.path}", flush=True)


if __name__ == '__main__':
    main()
