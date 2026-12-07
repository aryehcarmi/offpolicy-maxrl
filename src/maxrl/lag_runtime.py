"""Run or resume one immutable lag-window manifest on a single FP32 worker."""

import argparse
import fcntl
import json
import math
import os
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch

from .config import Config, Runtime, load_config, numerical_runtime
from .data import digest, load_panel
from .evaluate import generate_groups
from .lag_engine import MATCHED, RunManifest, apply_update, gradient_groups
from .metrics import accuracy, hardware
from .model import checkpoint_id, load_policy, save_policy
from .prompts import validate_prompt
from .rollout import stream_seed

REPO = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def checkpoint_hashes(path):
    return {f.relative_to(path).as_posix(): digest(f) for f in Path(path).rglob("*") if f.is_file()}


def check_hashes(path, expected):
    if not any(k.endswith((".bin", ".safetensors")) for k in expected) or checkpoint_hashes(path) != expected:
        raise ValueError(f"Checkpoint files differ from verified hashes: {path}")


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(value, file, allow_nan=False, sort_keys=True)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            file.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


class Worker:
    def __init__(self, manifest, out, device, hourly_usd):
        self.m = manifest
        self.out = Path(out)
        self.inputs = {k: Path(v) for k, v in manifest.inputs.items()}
        self.rt = Runtime(
            device=device, dtype="float32", generation_batch=8, score_batch=1, hourly_usd=hourly_usd
        )
        self.start = time.monotonic()
        self.totals = dict(
            responses=0,
            tokens=0,
            generated_responses=0,
            generated_tokens=0,
            optimizer_uses=0,
            old_probes=0,
            current_probes=0,
            refreshes=0,
        )
        self.seen_prompts = set()
        self.step = 0
        self.elapsed_before = 0.0
        self.last = {}
        self.checkpoint = None
        self.stage_timings = {}
        self.config = load_config(REPO / "configs/main.json")
        self.scorer = None

    def beat(self, stage, **extra):
        elapsed = self.elapsed_before + time.monotonic() - self.start
        cuda = torch.device(self.rt.device).type == "cuda"
        publish(
            self.out / "heartbeat.json",
            dict(
                job_id=self.out.name,
                stage=stage,
                step=self.step,
                timestamp=datetime.now(timezone.utc).isoformat(),
                checkpoint=self.checkpoint,
                elapsed_seconds=elapsed,
                **self.totals,
                loss=self.last.get("loss"),
                gradient_norm=self.last.get("gradient_norm"),
                validation_artifact=str(self.out / "validation" / f"{self.step:06}.json")
                if (self.out / "validation" / f"{self.step:06}.json").exists()
                else None,
                stage_timings=self.stage_timings,
                estimated_spend=None if self.rt.hourly_usd is None else elapsed / 3600 * self.rt.hourly_usd,
                peak_gpu_memory=torch.cuda.max_memory_allocated(self.rt.device) if cuda else 0,
                **extra,
            ),
        )

    def init_task(self):
        m = self.m
        if m.task == "countdown":
            from .lag_data import read_final_panel

            src = read(self.inputs["source_run"])
            cfg = Config(**src["config"])
            validate_prompt(src["prompt"])
            if (
                cfg.seed != m.seed
                or cfg.method != "count"
                or cfg.lr != 1e-6
                or cfg.model != self.config.model
                or cfg.revision != self.config.revision
                or (
                    cfg.prompts_per_step,
                    cfg.responses_per_prompt,
                    cfg.refresh_every,
                    cfg.max_new_tokens,
                    cfg.updates,
                )
                != (32, 8, 64, 377, 128)
                or numerical_runtime(src["runtime"]) != numerical_runtime(asdict(self.rt))
                or src["manifest_sha256"] != digest(self.inputs["split_manifest"])
            ):
                raise ValueError("Original Count trajectory does not match the frozen experiment")
            self.run_id = src["run_id"]
            self.sampler_id = self.run_id + "/step-000064"
            if m.arm in ("Fork", "Old-probes") and checkpoint_id(self.inputs["sampler64"]) != self.sampler_id:
                raise ValueError("Incorrect Count-64 sampler checkpoint for this trajectory")
            self.training = load_panel(self.inputs["split_manifest"], "train")
            self.validation = load_panel(self.inputs["split_manifest"], "validation")
            self.test = read_final_panel(self.inputs["final_panel"])
            if len(self.validation) != 128 or len(self.test) != 256:
                raise ValueError("Expected 128 validation and 256 new test puzzles")
            self.lr = 9e-6 if m.arm in ("F32", "F160") else 1e-6
        else:
            from .lag_sort import choose_rate, make_splits, read_calibration

            cal = self.inputs["calibration"]
            self.length = read_calibration(cal / "calibration.json" if cal.is_dir() else cal)["length"]
            splits = make_splits(self.length)
            self.training, self.validation, self.test = [splits[k] for k in ("train", "validation", "test")]
            self.sampler_id = checkpoint_id(self.config.model, self.config.revision)
            if m.lr is not None:
                self.lr = m.lr
            else:
                if "rates" in self.inputs:
                    rates = read(self.inputs["rates"])
                else:
                    curves = {method: {} for method in ("C", "Fresh", "SNIS")}
                    for p in self.inputs["tuning"].glob("*/manifest.json"):
                        candidate = RunManifest(**read(p))
                        if candidate.task != "sorting" or candidate.seed != 17:
                            continue
                        if not (p.parent / "complete.json").exists():
                            raise ValueError(f"Incomplete sorting tuning run {p.parent}")
                        if candidate.lr in curves[candidate.arm]:
                            raise ValueError("Duplicate tuning run for arm and rate")
                        curves[candidate.arm][candidate.lr] = {
                            i: read(p.parent / "validation" / f"{i:06}.json")["pass1"] for i in (16, 24, 32)
                        }
                    rates = {arm: choose_rate(curve) for arm, curve in curves.items()}
                if set(rates) != {"C", "SNIS", "Fresh"} or set(rates.values()) - {1e-6, 1e-5, 1e-4}:
                    raise ValueError("Incomplete sorting rates")
                self.lr = rates[m.arm if m.arm in rates else "C"]
        # Replaying the original without-replacement draws recovers the exact
        # Countdown prompt schedule and naturally continues it beyond global 128.
        max_step = max(m.batch_step(1), m.batch_step(m.end))
        prompt_rng = np.random.default_rng(stream_seed(m.seed, "training-prompt-order"))
        self.order = {
            i: prompt_rng.choice(len(self.training), 32, replace=False) for i in range(1, max_step + 1)
        }

    def group(self, model, tokenizer, puzzles, n, identity, role, step):
        arm = self.m.arm
        family = "F32" if arm == "F160" else arm
        # Shared candidate streams for stale sorting branches and paired validation.
        keyed = family if role in ("current-probes", "fresh", "refresh-once") else ""
        seed = stream_seed(self.m.seed, "lag-window-v1", self.m.task, role, step, keyed)
        pool = f"lag-window-v1/{self.m.task}/{self.m.seed}/{role}/{step}/{keyed}/{identity}"
        if self.m.task == "sorting":
            from .lag_sort import sample_sort_puzzle

            return [
                sample_sort_puzzle(
                    model,
                    tokenizer,
                    p,
                    n,
                    checkpoint_id=identity,
                    pool=pool,
                    seed=stream_seed(seed, p.puzzle_id),
                    microbatch=8,
                )
                for p in puzzles
            ]
        return generate_groups(
            model,
            tokenizer,
            puzzles,
            n,
            identity=identity,
            pool=pool,
            seed=seed,
            runtime=self.rt,
            token_cap=377,
        )

    def model_at(self, path):
        if path == self.config.model:
            return load_policy(path, revision=self.config.revision, device=self.rt.device)
        return load_policy(path, device=self.rt.device)

    def evaluate(self, model, tok, step, panel):
        test = panel == "test"
        target = self.out / ("sealed/test.json" if test else f"validation/{step:06}.json")
        if target.exists():
            prior = read(target)
            if prior["checkpoint_id"] != self.identity:
                raise ValueError(f"Conflicting evaluation {target}")
            return
        self.beat(f"evaluating-{panel}")
        started = time.monotonic()
        puzzles = self.test if test else self.validation
        if self.m.task == "sorting":
            from .lag_sort import exact_probability

            rows = []
            for i, p in enumerate(puzzles):
                if i % 16 == 0:
                    self.beat(f"evaluating-{panel}", completed_puzzles=i)
                prob = float(exact_probability(model, tok, p))
                rows.append(
                    dict(puzzle_id=p.puzzle_id, size=self.length, pass1=prob, pass8=1 - (1 - prob) ** 8)
                )
            nums = dict(evaluation_responses=0, evaluation_tokens=0)
        else:
            index = 0 if test or step == 0 else self.m.validation_steps.index(step)
            if self.m.arm == "F160" and not test:
                index += 1
            from itertools import groupby

            from .schema import read_responses

            groups = []
            n = 16 if test else 8
            # Each puzzle has its own keyed RNG. Resume even during an endpoint
            # evaluation, preserving every completed chunk and its generating policy.
            pieces = target.parent / (target.stem + "-draws")
            for i in range(0, len(puzzles), 8):
                batch = puzzles[i : i + 8]
                chunk_path = pieces / f"{i:06}.jsonl"
                if chunk_path.exists():
                    chunk = [
                        list(rows)
                        for _, rows in groupby(read_responses(chunk_path), key=lambda r: r.puzzle_id)
                    ]
                    if len(chunk) != len(batch) or any(
                        len(g) != n
                        or any(r.puzzle_id != p.puzzle_id or r.checkpoint_id != self.identity for r in g)
                        for p, g in zip(batch, chunk, strict=True)
                    ):
                        raise ValueError("Saved evaluation chunk conflicts with policy or panel")
                else:
                    chunk = self.group(model, tok, batch, n, self.identity, panel, index)
                    from .schema import write_responses

                    write_responses(chunk_path, (r for group in chunk for r in group), exclusive_writer=True)
                groups.extend(chunk)
                self.beat(f"evaluating-{panel}", completed_puzzles=min(i + 8, len(puzzles)))
            rows = []
            for p, g in zip(puzzles, groups, strict=True):
                s = accuracy([g])
                rows.append(
                    dict(puzzle_id=p.puzzle_id, size=len(p.numbers), pass1=s["pass@1"], pass8=s["pass@8"])
                )
            nums = dict(
                evaluation_responses=sum(map(len, groups)),
                evaluation_tokens=sum(sum(r.response_mask) for g in groups for r in g),
            )
        self.stage_timings[panel + "_seconds"] = time.monotonic() - started
        publish(
            target,
            dict(
                step=step,
                checkpoint_id=self.identity,
                source_sampler_id=self.sampler_id,
                responses=self.totals["responses"],
                tokens=self.totals["tokens"],
                pass1=float(np.mean([r["pass1"] for r in rows])),
                pass8=float(np.mean([r["pass8"] for r in rows])),
                evaluation_seconds=time.monotonic() - started,
                rows=rows,
                **nums,
            ),
        )

    def batch(self, model, tok, frozen, step):
        m = self.m
        idx = m.batch_step(step)
        puzzles = [self.training[i] for i in self.order[idx]]
        ids = [p.puzzle_id for p in puzzles]
        old = current = old_p = cur_p = None
        fresh = m.arm in ("Fresh", "F32", "F160")
        refresh = m.arm == "Refresh-once"
        calibrated = m.arm in ("M-raw", "M-match", "S-match", "Spend-on-training")
        oracle = m.arm in ("Oracle-match", "Oracle-shuffle")
        sorting = m.task == "sorting"
        equal = sorting and step == 1
        t0 = time.monotonic()
        if fresh or refresh:
            source = model if fresh else frozen
            candidates = self.group(
                source,
                tok,
                puzzles,
                8,
                self.identity if fresh else self.parent_id,
                "fresh" if fresh else "refresh-once",
                idx,
            )
        elif sorting:
            candidates = self.group(frozen, tok, puzzles, 8, self.sampler_id, "candidates", idx)
        else:
            from .lag_data import load_bank

            candidates = load_bank(self.inputs["bank_root"], "candidates", m.seed, idx, self.sampler_id, ids)
        if calibrated and not equal:
            if sorting:
                old = self.group(frozen, tok, puzzles, 16, self.sampler_id, "old-probes", idx)
            else:
                old = load_bank(self.inputs["bank_root"], "old-probes", m.seed, idx, self.sampler_id, ids)
            if sorting:
                current = self.group(model, tok, puzzles, 16, self.identity, "current-probes", idx)
            else:
                from .lag_data import sample_groups

                current = sample_groups(
                    model,
                    tok,
                    puzzles,
                    role="current-probes",
                    seed=m.seed,
                    step=idx,
                    checkpoint_id=self.identity,
                    arm=m.arm,
                    microbatch=self.rt.generation_batch,
                )
        if sorting and (calibrated or oracle):
            from .lag_sort import exact_probability

            old_p = [float(exact_probability(frozen, tok, p)) for p in puzzles]
            cur_p = old_p[:] if equal else [float(exact_probability(model, tok, p)) for p in puzzles]
        groups, specs, diagnostics = gradient_groups(
            m.arm,
            candidates,
            seed=m.seed,
            step=step,
            old=old,
            current=current,
            old_rates=old_p,
            current_rates=cur_p,
            equal_policies=equal,
        )
        if sorting and (calibrated or oracle):
            diagnostics.update(
                exact_old_rates=old_p, exact_current_rates=cur_p, privileged_oracle_update=oracle
            )
        is_reuse = m.arm == "R2" and step % 2 == 0
        acquired = [] if is_reuse else list(candidates)
        generated = list(candidates) if sorting or fresh or refresh else []
        if old is not None:
            acquired += old + current
            generated += (old if sorting else []) + current
        count = lambda bank: sum(map(len, bank))
        tokens = lambda bank: sum(sum(r.response_mask) for g in bank for r in g)
        measurements = dict(
            added_responses=count(acquired),
            added_tokens=tokens(acquired),
            generated_responses=count(generated),
            generated_tokens=tokens(generated),
            optimizer_uses=count(groups),
            old_probes=count(old or []),
            current_probes=count(current or []),
            refreshes=int(refresh and step == 1),
            puzzle_ids=ids,
            generation_seconds=time.monotonic() - t0,
        )
        if sorting and m.arm == "M-match":
            from .mechanism import multiplier

            exact = multiplier(cur_p, old_p)
            measurements["multiplier_mae"] = float(np.mean(np.abs(exact - diagnostics["multipliers"])))
            for name, truth in (("old_rates", old_p), ("current_rates", cur_p)):
                measurements[name + "_mae"] = (
                    None if equal else float(np.mean(np.abs(np.asarray(truth) - diagnostics[name])))
                )
        if not (fresh or refresh or sorting):
            from .lag_data import bank_path

            candidate = bank_path(self.inputs["bank_root"], "candidates", m.seed, idx)
            measurements["candidate_sha256"] = read(candidate / "bank.json")["rows_sha256"]
        return groups, specs, measurements, diagnostics

    def verify_related(self, directory, arm):
        prev = RunManifest(**read(directory / "manifest.json"))
        if (prev.task, prev.arm, prev.seed, prev.base_commit) != (
            self.m.task,
            arm,
            self.m.seed,
            self.m.base_commit,
        ):
            raise ValueError(f"Wrong {arm} reference for {self.m.task} seed {self.m.seed}")
        marker = directory / {"C": "schedule-ready.json", "F32": "continuation-ready.json"}[arm]
        if not marker.is_file():
            marker = directory / "complete.json"
        if not marker.is_file():
            raise ValueError(f"Incomplete {arm} reference")
        receipt = read(marker)
        if receipt["manifest_key"] != prev.key or receipt["step"] != prev.end:
            raise ValueError(f"Unpaired {arm} receipt")
        return prev

    def publish_training_endpoint(self):
        name = {"C": "schedule-ready.json", "F32": "continuation-ready.json"}.get(self.m.arm)
        if self.step != self.m.end or name is None:
            return
        publish(
            self.out / name,
            dict(
                step=self.step,
                manifest_key=self.m.key,
                parent_id=self.parent_id,
                checkpoint_id=self.identity,
                checkpoint=str(Path(self.checkpoint).relative_to(self.out)),
            ),
        )

    def target_length(self, step, measure):
        if self.m.arm not in MATCHED:
            return None
        ref = read(self.inputs["count_run"] / "steps" / f"{step:06}" / "metrics.json")
        if (
            ref["puzzle_ids"] != measure["puzzle_ids"]
            or ref.get("candidate_sha256") != measure.get("candidate_sha256")
            or ref["parent_id"] != self.parent_id
            or ref["step"] != step
            or ref["rate"] != self.lr
        ):
            raise ValueError("Reference length schedule must pair by parent, step, rate and prompts")
        return self.lr * ref["gradient_norm"]

    def record(self, model, tok, step, stats, acquired, diagnostics):
        self.step = step
        self.stage_timings.update(
            generation_seconds=acquired["generation_seconds"], backward_seconds=stats["backward_seconds"]
        )
        for key, source in (
            ("responses", "added_responses"),
            ("tokens", "added_tokens"),
            ("generated_responses", "generated_responses"),
            ("generated_tokens", "generated_tokens"),
            ("optimizer_uses", "optimizer_uses"),
            ("refreshes", "refreshes"),
            ("old_probes", "old_probes"),
            ("current_probes", "current_probes"),
        ):
            self.totals[key] += acquired[source]
        self.seen_prompts.update(acquired["puzzle_ids"])
        self.last = stats
        self.identity = f"lag-window-v1/{self.m.key}/step-{step:06}"
        root = self.out / "steps"
        root.mkdir(exist_ok=True)
        dest = root / f"{step:06}"
        self.beat("checkpointing")
        start = time.monotonic()
        with TemporaryDirectory(dir=root, prefix=".prepare-") as temp:
            staged = Path(temp) / "step"
            staged.mkdir()
            save_policy(model, tok, staged / "checkpoint", self.identity)
            publish(staged / "checkpoint-sha256.json", checkpoint_hashes(staged / "checkpoint"))
            publish(
                staged / "metrics.json",
                dict(
                    **stats,
                    **{k: v for k, v in acquired.items() if k not in self.totals},
                    **self.totals,
                    diagnostics=diagnostics,
                    unique_prompts=len(self.seen_prompts),
                    step=step,
                    batch_step=self.m.batch_step(step),
                    manifest_key=self.m.key,
                    parent_id=self.parent_id,
                    checkpoint_id=self.identity,
                    elapsed_seconds=self.elapsed_before + time.monotonic() - self.start,
                    checkpoint_seconds=time.monotonic() - start,
                ),
            )
            staged.rename(dest)
        self.checkpoint = str(dest / "checkpoint")
        self.stage_timings["checkpoint_seconds"] = time.monotonic() - start
        self.beat("checkpoint-ready")
        # Each earlier step retains its measurements; only the last complete
        # state is needed to resume deterministic, momentum-free SGD.
        if step > 1:
            prev = root / f"{step - 1:06}" / "checkpoint"
            if prev.exists() and checkpoint_id(prev) == f"lag-window-v1/{self.m.key}/step-{step - 1:06}":
                shutil.rmtree(prev)

    def prior_steps(self, directory, expected_key):
        records = []
        root = directory / "steps"
        for i, path in enumerate(sorted(root.glob("[0-9]*")), 1):
            rec = read(path / "metrics.json")
            expected_start = 33 if (directory == self.out and self.m.arm == "F160") else 1
            if rec["step"] != i + expected_start - 1 or rec["manifest_key"] != expected_key:
                raise ValueError("Checkpoint history is incomplete or belongs to a different manifest")
            self.seen_prompts.update(rec["puzzle_ids"])
            records.append(rec)
        return records

    def restore(self, record, directory):
        self.totals = {key: record[key] for key in self.totals}
        self.step, self.last = record["step"], record
        self.identity = record["checkpoint_id"]
        path = directory / "steps" / f"{self.step:06}" / "checkpoint"
        check_hashes(path, read(path.parent / "checkpoint-sha256.json"))
        if checkpoint_id(path) != self.identity:
            raise ValueError("Checkpoint identity differs from last committed step")
        self.checkpoint = str(path)
        return path

    def old_probes(self):
        from .lag_data import load_bank, sample_groups, store_bank, verified_source

        info, hashes, identity = verified_source(
            self.inputs["source_run"].parent, self.inputs["sampler64"], self.inputs["split_manifest"]
        )
        if info["config"]["seed"] != self.m.seed or identity != self.sampler_id:
            raise ValueError("Old-probe source differs from the branch manifest")
        model, tok = self.model_at(self.inputs["sampler64"])
        for step in range(1, 33):
            self.step = step
            index = 96 + step
            puzzles = [self.training[i] for i in self.order[index]]
            ids = [p.puzzle_id for p in puzzles]
            args = (self.inputs["bank_root"], "old-probes", self.m.seed, index, self.sampler_id)
            try:
                groups = load_bank(*args, ids)
            except FileNotFoundError:
                self.beat("sampling-old-probes")
                groups = sample_groups(
                    model,
                    tok,
                    puzzles,
                    role="old-probes",
                    seed=self.m.seed,
                    step=index,
                    checkpoint_id=self.sampler_id,
                    microbatch=8,
                )
                store_bank(
                    *args,
                    groups,
                    origin={"kind": "independent-old-probes", "run_sha256": hashes["output/run.json"]},
                )
            self.totals["generated_responses"] += sum(map(len, groups))
            self.totals["generated_tokens"] += sum(sum(r.response_mask) for g in groups for r in g)
            self.beat("old-probe-bank-ready")
        publish(self.out / "complete.json", dict(manifest_key=self.m.key, step=32, **self.totals))

    def fork_done(self, model, tok, checkpoint):
        path = self.out / "parent" / "checkpoint"
        if not path.exists():
            save_policy(model, tok, path, self.identity)
        if checkpoint_id(path) != self.identity:
            raise ValueError("Parent publication conflicts with an earlier fork")
        expected = path.parent / "checkpoint-sha256.json"
        if expected.exists():
            check_hashes(path, read(expected))
        else:
            publish(expected, checkpoint_hashes(path))
        self.checkpoint = str(path)
        publish(
            self.out / "parent" / "ready.json",
            dict(
                checkpoint="checkpoint",
                checkpoint_id=self.identity,
                origin=checkpoint,
                seed=self.m.seed,
                source_sampler_id=self.sampler_id,
                sha256=read(expected),
            ),
        )
        self.beat("parent-ready")
        # Fork reconstruction is common pre-intervention work.
        self.totals["responses"] = self.totals["tokens"] = 0
        self.evaluate(model, tok, 0, "validation")
        publish(
            self.out / "complete.json",
            dict(
                manifest_key=self.m.key,
                step=0,
                checkpoint="parent/checkpoint",
                checkpoint_id=self.identity,
                checkpoint_origin=checkpoint,
                source_sampler_id=self.sampler_id,
            ),
        )
        self.beat("complete")

    def replay_reference(self):
        source = self.inputs["source_run"].parent
        p = source / "metrics.jsonl"
        if digest(p) != read(source.parent / "attempt.json")["sha256"]["output/metrics.jsonl"]:
            raise ValueError("Historical training metrics failed checksum verification")
        rows = [json.loads(line) for line in p.read_text().splitlines()]
        history = {r["step"]: r for r in rows if r["split"] == "train" and 65 <= r["step"] <= 96}
        if set(history) != set(range(65, 97)) or any(
            r["sampler_id"] != self.sampler_id for r in history.values()
        ):
            raise ValueError("Original replay reference is incomplete or uses a different sampler")
        return history

    def verify_replay(self, index, actual, history):
        from .lag_data import bank_path
        from .saved_trajectory import LOG_NORM_TOL

        source_norm = history[index]["gradient_norm"]
        path = bank_path(self.inputs["bank_root"], "candidates", self.m.seed, index)
        if read(path / "bank.json")["origin"]["kind"] == "regenerated":
            self.regenerated_prefix = True
        error = (
            0.0
            if actual == source_norm
            else abs(math.log(actual / source_norm))
            if min(actual, source_norm) > 0
            else None
        )
        matched = error is not None and error <= LOG_NORM_TOL
        if not self.regenerated_prefix and not matched:
            raise ValueError(
                f"Historical replay norm mismatch at global {index}: "
                f"observed {actual}, original {source_norm}, log tolerance {LOG_NORM_TOL}"
            )
        return dict(
            global_step=index,
            historical_gradient_norm=source_norm,
            abs_log_gradient_norm_ratio=error,
            log_norm_tolerance=LOG_NORM_TOL,
            archived_prefix=not self.regenerated_prefix,
            within_tolerance=matched,
        )

    def recovered_step(self, index):
        self.beat("candidate-bank-ready", global_step=index)

    def train(self):
        m = self.m
        self.init_task()
        if m.arm == "Old-probes":
            self.old_probes()
            return
        fork = m.arm == "Fork"
        if fork:
            from .lag_data import prepare_banks

            self.beat("recovering-candidates")
            prepare_banks(
                "recover",
                self.inputs["source_run"].parent,
                self.inputs["sampler64"],
                self.inputs["split_manifest"],
                self.inputs["bank_root"],
                97 if "retained96" in self.inputs else 65,
                128,
                self.rt.device,
                on_step=self.recovered_step,
            )
        retained = fork and "retained96" in self.inputs
        if m.task == "sorting":
            initial = self.config.model
            self.identity = self.parent_id = self.sampler_id
        elif fork:
            initial = self.inputs["retained96" if retained else "sampler64"]
            self.identity = self.parent_id = checkpoint_id(initial)
            if retained:
                if self.identity != self.run_id + "/step-000096":
                    raise ValueError("Retained Count-96 identity does not match source trajectory")
                hashes = read(self.inputs["source_run"].parent.parent / "attempt.json")["sha256"]
                prefix = "output/checkpoints/step-000096/"
                retained_hashes = {k[len(prefix) :]: v for k, v in hashes.items() if k.startswith(prefix)}
                check_hashes(initial, retained_hashes)
        else:
            initial = self.inputs["parent"]
            check_hashes(initial, read(initial.parent / "checkpoint-sha256.json"))
            self.identity = self.parent_id = checkpoint_id(initial)
            baseline = read(self.inputs["parent_validation"])
            if (
                baseline["checkpoint_id"] != self.identity
                or baseline["step"] != 0
                or baseline.get("source_sampler_id") != self.sampler_id
            ):
                raise ValueError("Parent and shared step-zero validation must belong to this Count seed")
            if m.arm != "F160":
                publish(self.out / "validation" / "000000.json", baseline)
        if m.arm in MATCHED:
            self.verify_related(self.inputs["count_run"], "C")
        if m.arm == "F160":
            path = self.inputs["continuation"]
            pred = self.verify_related(path, "F32")
            hist = self.prior_steps(path, pred.key)
            if len(hist) != 32 or hist[-1]["parent_id"] != self.parent_id:
                raise ValueError("Extended Fresh must continue the exact paired F32 endpoint")
            initial = self.restore(hist[-1], path)
        own = self.prior_steps(self.out, m.key)
        if fork and not retained:
            history = self.replay_reference()
            self.regenerated_prefix = bool(own and not own[-1]["replay_check"]["archived_prefix"])
        if own:
            if own[-1]["parent_id"] != self.parent_id:
                raise ValueError("A different fork produced this checkpoint")
            initial = self.restore(own[-1], self.out)
            self.elapsed_before = own[-1]["elapsed_seconds"]
        self.beat("loading")
        model, tok = self.model_at(initial)
        if retained:
            self.fork_done(model, tok, "retained")
            return
        frozen = None
        if m.task == "sorting":
            from .lag_sort import label_tokens, sort_sequence_logprobs

            labels = label_tokens(tok, self.length)
            self.scorer = lambda policy, rows: sort_sequence_logprobs(policy, rows, labels)
            if m.arm != "Fresh":
                frozen, _ = self.model_at(self.config.model)
                frozen.requires_grad_(False)
        elif m.arm == "Refresh-once":
            frozen, _ = self.model_at(self.inputs["parent"])
            frozen.requires_grad_(False)
        if m.task == "sorting" and self.step == 0:
            self.evaluate(model, tok, 0, "validation")
        # An interruption after publishing a step but before its validation is recoverable.
        if own:
            self.publish_training_endpoint()
        if own and self.step in m.validation_steps and not fork:
            self.evaluate(model, tok, self.step, "validation")
        for step in range(self.step + 1, m.end + 1):
            self.beat("preparing-batch", next_step=step)
            groups, specs, measure, diag = self.batch(model, tok, frozen, step)
            self.beat("backward", next_step=step)
            start = time.monotonic()
            stats = apply_update(
                model,
                groups,
                specs,
                self.lr,
                target_length=self.target_length(step, measure),
                scorer=self.scorer,
            )
            stats["backward_seconds"] = time.monotonic() - start
            if fork:
                stats["replay_check"] = self.verify_replay(
                    m.batch_step(step), stats["gradient_norm"], history
                )
            self.record(model, tok, step, stats, measure, diag)
            self.publish_training_endpoint()
            if not fork and step in m.validation_steps:
                self.evaluate(model, tok, step, "validation")
        if fork:
            self.fork_done(model, tok, "reconstructed")
        else:
            if not (m.task == "sorting" and m.seed == 17):
                self.evaluate(model, tok, self.step, "test")
            publish(
                self.out / "complete.json",
                dict(
                    step=self.step,
                    manifest_key=m.key,
                    checkpoint=str(Path(self.checkpoint).relative_to(self.out)),
                    checkpoint_id=self.identity,
                ),
            )
            self.beat("complete")


def run(manifest, out, *, device="cuda", hourly_usd=None):
    m = RunManifest(**read(manifest))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = out / "manifest.json"
        if frozen.exists() and RunManifest(**read(frozen)).key != m.key:
            raise ValueError("Run directory belongs to a different immutable manifest")
        publish(frozen, asdict(m))
        if (out / "complete.json").exists():
            if read(out / "complete.json")["manifest_key"] != m.key:
                raise ValueError("Conflicting completion receipt")
            return
        worker = Worker(m, out, device, hourly_usd)
        publish(out / "hardware.json", hardware(worker.rt))
        try:
            if m.arm == "Calibrate":
                from .lag_sort import calibrate

                worker.beat("calibrating")
                calibrate(out / "calibration.json", device)
                publish(out / "complete.json", dict(step=0, manifest_key=m.key))
                worker.beat("complete")
            else:
                worker.train()
        except Exception as exc:
            worker.beat("failed", failure_type=type(exc).__name__, failure=str(exc))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--hourly-usd", type=float)
    args = p.parse_args()
    if args.smoke:
        from .lag_engine_smoke import smoke

        smoke(args.out, device=args.device)
    elif args.manifest:
        run(args.manifest, args.out, device=args.device, hourly_usd=args.hourly_usd)
    else:
        p.error("Supply --manifest or --smoke")


if __name__ == "__main__":
    main()
