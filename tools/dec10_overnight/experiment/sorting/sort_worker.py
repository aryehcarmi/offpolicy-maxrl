"""Isolated exploratory sorting, using the frozen generation, SGD and evaluation functions."""
import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from maxrl.lag_engine import RunManifest, apply_update
from maxrl.lag_runtime import REPO, Worker, checkpoint_hashes, publish, read
from maxrl.lag_sort import label_tokens, sort_sequence_logprobs
from maxrl.model import save_policy

LABEL = "added Dec 10, exploratory"
CALIBRATION = Path(__file__).with_name("calibration.json")
CALIBRATION_SHA = "9216f8d2b0360936591a5db89d3fa8a69961cc9bbfdf906c23f43d816e62e301"
RATES = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4)
REFERENCE = {
    "src/maxrl/lag_runtime.py": "fdd2f7f6bb198dc9146ee94c83ed8bdbb39588af2f426fbc084a7f5a944752c6",
    "src/maxrl/lag_sort.py": "058760e2c9ffcc1fb1f81f5b9ffef7c8afaf1f8839d894d771cf100e7bb907d8",
    "src/maxrl/lag_engine.py": "033fea18ee29ff94fe1dff467eb580f6ed17bacad0ec6d79e2acf949e4240eb3",
    "src/maxrl/train.py": "69dd903692b2719c113cbd3903a4a9e3984a88af5b457f02da543790d8491460",
    "src/maxrl/estimators.py": "8ac6da1c2d67acaacad29ae9845e740bd4ae539634feb1922900ff2e449f70ba",
    "src/maxrl/mechanism.py": "430689355346546f67d4648890b7454cca58460e70c4021005764870a362c3cb",
    "src/maxrl/model.py": "85b76ff46a1272f5b62ba688ac660ddbb2b362d4e3eec6f39d2f6634d8119446",
    "src/maxrl/rollout.py": "45f3ee7ea441b56379bae2efbb67d21fcbc8c30e40d769eb0405840c13ed4592",
    "configs/main.json": "0c67cdad929e343b2cea8d38f1c535b927ff4fa3cf77e3b3963ea27ab3492564",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_source():
    for path, expected in REFERENCE.items():
        if sha(REPO / path) != expected:
            raise ValueError(f"Sorting release source hash differs: {path}")
    if sha(CALIBRATION) != CALIBRATION_SHA:
        raise ValueError("Calibration bytes differ from the verified sorting release")


@dataclass(frozen=True)
class Design:
    seed: int
    rule: str
    lr: float
    refresh: int = 0

    def __post_init__(self):
        if self.rule not in {"SNIS", "C", "Fresh", "Oracle-own"} or self.lr not in RATES:
            raise ValueError("Unexpected sorting rule or learning rate")
        if self.seed not in (17, *range(201, 206)) or self.refresh not in (0, 8, 16):
            raise ValueError("Unexpected sorting seed or sampler interval")
        if self.refresh and (self.rule == "Fresh" or self.seed == 17):
            raise ValueError("Unexpected refresh in a tuning or Fresh run")

    @classmethod
    def from_request(cls, request):
        return cls(seed=int(request["seed"]), rule=request["arm"],
                   lr=float(request["rate"]), refresh=int(request.get("refresh", 0)))

    @property
    def task(self):
        return "sorting"

    @property
    def arm(self):
        # Oracle-match's choice of per-puzzle scalar and frozen streams, with its
        # step-length matching omitted at the optimizer boundary below.
        return "Oracle-match" if self.rule == "Oracle-own" else self.rule

    @property
    def inputs(self):
        return {"calibration": str(CALIBRATION)}

    end = RunManifest.end
    validation_steps = RunManifest.validation_steps
    batch_step = RunManifest.batch_step

    @property
    def key(self):
        data = dict(**asdict(self), label=LABEL, calibration=CALIBRATION_SHA, code=sha(__file__))
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def refresh_sampler(design, current, frozen, step):
    if design.refresh and step > 1 and (step - 1) % design.refresh == 0:
        frozen.load_state_dict(current.state_dict(), strict=True)
        frozen.requires_grad_(False).eval()
        return True
    return False


def train(request, output, device="cuda"):
    verify_source()
    design = Design.from_request(request)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    # The coordinator gives each attempt a fresh directory, never a previous partial run.
    if any(out.iterdir()):
        raise FileExistsError(f"Sorting attempt directory is populated: {out}")
    worker = Worker(design, out, device, request.get("hourly_usd"))
    publish(out / "manifest.json", dict(**asdict(design), label=LABEL, task="sorting",
            manifest_key=design.key, source=REFERENCE, calibration_sha256=CALIBRATION_SHA))
    try:
        worker.init_task()
        worker.identity = worker.parent_id = worker.sampler_id
        worker.beat("loading")
        model, tok = worker.model_at(worker.config.model)
        sampler = None
        if design.rule != "Fresh":
            sampler, _ = worker.model_at(worker.config.model)
            sampler.requires_grad_(False).eval()
        choices = label_tokens(tok, worker.length)
        worker.scorer = lambda policy, rows: sort_sequence_logprobs(policy, rows, choices)
        worker.evaluate(model, tok, 0, "validation")
        for step in range(1, design.end + 1):
            refreshed = refresh_sampler(design, model, sampler, step)
            if refreshed:
                worker.sampler_id = worker.identity
            worker.beat("preparing-batch", next_step=step)
            groups, specs, acquired, diagnostics = worker.batch(model, tok, sampler, step)
            worker.beat("backward", next_step=step)
            start = time.monotonic()
            # Omitting target_length is the frozen SNIS/Count/Fresh update and
            # gives the own-rate multiplier its measured gradient times its own rate.
            stats = apply_update(model, groups, specs, worker.lr, scorer=worker.scorer)
            if stats["requested_displacement"] != worker.lr * stats["gradient_norm"]:
                raise ArithmeticError("Requested step differs from rate times gradient norm")
            if not all(math.isfinite(stats[k]) for k in ("gradient_norm", "loss", "realized_displacement")):
                raise FloatingPointError("Nonfinite loss, gradient or displacement")
            stats["backward_seconds"] = time.monotonic() - start
            for key, src in (("responses","added_responses"), ("tokens","added_tokens"),
                             ("generated_responses","generated_responses"), ("generated_tokens","generated_tokens"),
                             ("optimizer_uses","optimizer_uses"), ("old_probes","old_probes"),
                             ("current_probes","current_probes")):
                worker.totals[key] += acquired[src]
            worker.totals["refreshes"] += int(refreshed)
            worker.step = step
            worker.last = stats
            worker.identity = f"dec10-sorting/{design.key}/step-{step:06}"
            publish(out / "steps" / f"{step:06}" / "metrics.json",
                    dict(**stats, acquisition=acquired, diagnostics=diagnostics, step=step,
                         checkpoint_id=worker.identity, source_sampler_id=worker.sampler_id,
                         elapsed_seconds=time.monotonic()-worker.start, **worker.totals))
            if step in design.validation_steps:
                worker.evaluate(model, tok, step, "validation")
                validation = read(out / "validation" / f"{step:06}.json")
                if validation["pass1"] == 0:
                    raise FloatingPointError("Validation pass@1 collapsed to zero")
        worker.beat("checkpointing")
        checkpoint = out / "steps" / f"{design.end:06}" / "checkpoint"
        save_policy(model, tok, checkpoint, worker.identity)
        publish(checkpoint.parent / "checkpoint-sha256.json", checkpoint_hashes(checkpoint))
        if design.seed != 17:
            worker.evaluate(model, tok, design.end, "test")
        record = dict(label=LABEL, manifest_key=design.key, checkpoint_id=worker.identity,
                      checkpoint=str(checkpoint.relative_to(out)), step=design.end,
                      elapsed_seconds=time.monotonic()-worker.start, **worker.totals)
        validation_by_update = {
            str(step): {key: values[key] for key in ("pass1", "pass8")}
            for step in design.validation_steps
            for values in [read(out / "validation" / f"{step:06}.json")]
        }
        test = read(out / "sealed/test.json") if design.seed != 17 else None
        result = dict(**record, seed=design.seed, arm=design.rule, rate=design.lr,
                      refresh=design.refresh, validation=validation_by_update[str(design.end)],
                      validation_by_update=validation_by_update,
                      test={key: test[key] for key in ("pass1", "pass8")} if test else None,
                      checkpoint_hashes=str((checkpoint.parent / "checkpoint-sha256.json").relative_to(out)),
                      test_file="sealed/test.json" if test else None)
        publish(out / "result.json", result)
        publish(out / "complete.json", record)
        worker.beat("complete")
        return result
    except Exception as exc:
        worker.beat("failed", failure_type=type(exc).__name__, failure=str(exc))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--request", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    print(json.dumps(train(read(args.request), args.out, args.device)))
