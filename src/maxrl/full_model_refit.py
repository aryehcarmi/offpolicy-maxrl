"""Exploratory per-parameter-set refitting from published full-model batch moments."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from . import mechanism
from .full_model_bootstrap import N_BATCHES, N_RESAMPLES
from .full_model_extension import PROTOCOL
from .full_model_panel import RMS_SCALED_TOL, SETS

LABEL = "scale refit on each parameter set, exploratory"
METHODS = ("count", "snis", "uncorrected", "assigned", "shuffled", "difficulty", "known_t")
ROOT = Path(__file__).resolve().parents[2] / "results/mechanism/full-model/extension"
BATCHES = list(range(N_BATCHES))
SCHEMA_VERSION = 1


def _load(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _validate_panel(summary, panel):
    check = summary["rms_validation"]
    size = len(summary["puzzle_ids"]) + 1
    if (summary["panel"] != panel or summary["protocol"] != PROTOCOL or summary["batches"] != BATCHES
            or check["batches_checked"] != BATCHES or check["pairs_checked"] != N_BATCHES * size * (size + 1) // 2
            or check["tolerance"] != RMS_SCALED_TOL or not 0 <= check["max_scaled_error"] <= RMS_SCALED_TOL):
        raise ValueError(f"expected a verified 64-batch extension summary for {panel}")
    if set(summary["sets"]) != set(SETS):
        raise ValueError(f"incorrect parameter sets in {panel}")
    for name in SETS:
        if set(summary["sets"][name]["methods"]) != set(METHODS):
            raise ValueError(f"incorrect methods in {panel}/{name}")


def _batch_moments(subset, method):
    rows = subset["methods"][method]["per_batch"]
    if [row["batch"] for row in rows] != BATCHES:
        raise ValueError(f"missing or misordered candidate batches for {method}")
    q = np.asarray([row["gradient_norm2"] for row in rows], dtype=np.float64)
    dots = np.asarray([row["gradient_dot_reference"] for row in rows], dtype=np.float64)
    ref2 = float(subset["reference_norm2"])
    if (not np.isfinite(q).all() or not np.isfinite(dots).all() or not np.isfinite(ref2)
            or np.any(q < 0) or ref2 < 0):
        raise ValueError(f"invalid gradient moments for {method}")
    return q, dots, ref2


def _realize(q, dots, ref2):
    """Represent each batch's mean squared norm and mean dot with R in two dimensions.

    Each shuffled batch has 20 variants. Their fixed multiplicity cancels from
    the pooled least-squares fit and its mean loss; averaging their directions
    would instead lose the within-batch component of the squared norms.
    """
    norm = np.sqrt(ref2)
    if norm == 0 and np.any(dots != 0):
        raise ValueError("nonzero inner product with a zero reference")
    parallel = dots / norm if norm > 0 else np.zeros_like(dots)
    projection2 = parallel**2
    perpendicular2 = q - projection2
    slack = 64 * np.finfo(np.float64).eps * np.maximum(q, projection2)
    if np.any(perpendicular2 < -slack):
        raise ValueError("batch moments violate the Cauchy-Schwarz bound")
    vectors = np.column_stack((parallel, np.sqrt(np.maximum(perpendicular2, 0))))
    return vectors, np.array([norm, 0.0])


def _losses(vectors, reference, scale):
    return np.square(scale * vectors - reference).sum(axis=1)


def fit_summary(discovery, discovery_hash):
    _validate_panel(discovery, "discovery")
    scales, diagnostics = {}, {}
    for name in SETS:
        subset = discovery["sets"][name]
        scales[name], diagnostics[name] = {}, {}
        for method in METHODS:
            q, dots, ref2 = _batch_moments(subset, method)
            vectors, reference = _realize(q, dots, ref2)
            scale = mechanism.fit_scalar(vectors[None], reference)
            scales[name][method] = scale
            diagnostics[name][method] = {"mean_gradient_norm2": float(q.mean()),
                                         "mean_gradient_dot_reference": float(dots.mean()),
                                         "reference_norm2": ref2,
                                         "scaled_error": float(_losses(vectors, reference, scale).mean())}
    return {"schema_version": SCHEMA_VERSION, "label": LABEL, "panel": "discovery",
            "discovery_summary_sha256": discovery_hash, "source_protocol": PROTOCOL,
            "candidate_batches": BATCHES, "fit_function": "maxrl.mechanism.fit_scalar",
            "scales": scales, "discovery_fit": diagnostics}


def _interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def apply_summary(confirmation, confirmation_hash, fit_record, scales_hash):
    _validate_panel(confirmation, "confirmation")
    seed = mechanism.derived_seed(mechanism.BOOTSTRAP_SEED, "full-model-extension", "confirmation")
    bootstrap = confirmation["bootstrap"]
    if (bootstrap["seed"] != seed or bootstrap["replicates"] != N_RESAMPLES or bootstrap["confidence"] != .95):
        raise ValueError("published confirmation bootstrap differs from the extension protocol")
    draws = np.random.default_rng(seed).integers(N_BATCHES, size=(N_RESAMPLES, N_BATCHES))
    sets = {}
    for name in SETS:
        subset = confirmation["sets"][name]
        methods, losses = {}, {}
        for method in METHODS:
            scale = float(fit_record["scales"][name][method])
            if not np.isfinite(scale) or scale < 0:
                raise ValueError(f"invalid discovery scale for {name}/{method}")
            vectors, reference = _realize(*_batch_moments(subset, method))
            losses[method] = _losses(vectors, reference, scale)
            methods[method] = {"scale": scale, "scaled_error": float(losses[method].mean()),
                               "ci95": _interval(losses[method][draws].mean(1))}
        contrasts = {}
        for method in ("count", "shuffled"):
            difference = losses[method] - losses["assigned"]
            contrasts[f"{method}_minus_assigned"] = {
                "difference": float(difference.mean()), "ci95": _interval(difference[draws].mean(1))}
        sets[name] = {"methods": methods, "contrasts": contrasts}
    return {"schema_version": SCHEMA_VERSION, "label": LABEL, "panel": "confirmation", "source_protocol": PROTOCOL,
            "discovery_summary_sha256": fit_record["discovery_summary_sha256"], "discovery_scales_sha256": scales_hash,
            "confirmation_summary_sha256": confirmation_hash, "candidate_batches": BATCHES,
            "bootstrap": {"seed": seed, "replicates": N_RESAMPLES, "confidence": .95, "unit": "candidate_batch",
                          "reference_panel": "confirmation", "reference_fixed": True,
                          "scale_panel": "discovery", "scales_fixed": True},
            "parameter_sets": sets}


def _write_record(path, record):
    """Publish an immutable complete file and accept byte-identical retries."""
    data = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        source = Path(temp) / "record.json"
        source.write_bytes(data)
        try:
            os.link(source, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise FileExistsError(f"existing record differs: {path}") from None


def fit(discovery_path, out):
    discovery, discovery_hash = _load(discovery_path)
    result = fit_summary(discovery, discovery_hash)
    _write_record(out, result)
    return result


def apply(discovery_path, scales_path, confirmation_path, out):
    discovery, discovery_hash = _load(discovery_path)
    fit_record, scales_hash = _load(scales_path)
    if fit_record != fit_summary(discovery, discovery_hash):
        raise ValueError("discovery refit record does not match its source summary")
    confirmation, confirmation_hash = _load(confirmation_path)
    result = apply_summary(confirmation, confirmation_hash, fit_record, scales_hash)
    _write_record(out, result)
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    stages = args.add_subparsers(dest="stage", required=True)
    fit_args = stages.add_parser("fit")
    apply_args = stages.add_parser("apply")
    for cmd in (fit_args, apply_args):
        cmd.add_argument("--discovery", type=Path, default=ROOT / "discovery/summary.json")
    fit_args.add_argument("--out", type=Path, default=ROOT / "discovery/refit-scales.json")
    apply_args.add_argument("--scales", type=Path, default=ROOT / "discovery/refit-scales.json")
    apply_args.add_argument("--confirmation", type=Path, default=ROOT / "confirmation/summary.json")
    apply_args.add_argument("--out", type=Path, default=ROOT / "confirmation/refit-summary.json")
    opts = args.parse_args()
    if opts.stage == "fit":
        fit(opts.discovery, opts.out)
    else:
        apply(opts.discovery, opts.scales, opts.confirmation, opts.out)


if __name__ == "__main__":
    main()
