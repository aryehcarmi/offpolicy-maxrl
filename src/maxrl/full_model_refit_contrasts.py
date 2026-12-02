"""Paired contrasts added after the original confirmation refit table was read."""

import numpy as np

from . import full_model_refit as refit


def uncorrected_contrasts(folder, record):
    """Compare confirmation losses at the published discovery scales using the original draws."""
    summary, digest = refit._load(folder / "summary.json")
    if digest != record["confirmation_summary_sha256"]:
        raise ValueError("confirmation moments differ from the published refit source")

    bootstrap = record["bootstrap"]
    n_batches = len(record["candidate_batches"])
    draws = np.random.default_rng(bootstrap["seed"]).integers(
        n_batches, size=(bootstrap["replicates"], n_batches)
    )
    contrasts = {}
    for name, subset in summary["sets"].items():
        scales = record["parameter_sets"][name]["methods"]
        losses = {}
        for method in ("count", "assigned", "uncorrected"):
            vectors, reference = refit._realize(*refit._batch_moments(subset, method))
            losses[method] = refit._losses(vectors, reference, scales[method]["scale"])
        contrasts[name] = {}
        for method in ("count", "assigned"):
            difference = losses[method] - losses["uncorrected"]
            contrasts[name][f"{method}_minus_uncorrected"] = {
                "difference": float(difference.mean()),
                "ci95": refit._interval(difference[draws].mean(axis=1)),
            }
    return contrasts
