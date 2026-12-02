import hashlib
import json

import numpy as np
import pytest

from maxrl import full_model_refit as refit
from maxrl import mechanism


def synthetic(panel, seed):
    rng = np.random.default_rng(seed)
    ids = list("xyz")
    result = {"panel": panel, "protocol": refit.PROTOCOL, "batches": list(range(64)), "puzzle_ids": ids,
              "rms_validation": {"batches_checked": list(range(64)), "pairs_checked": 640,
                                 "tolerance": .001, "max_scaled_error": .00001},
              "bootstrap": {"seed": mechanism.derived_seed(62305, "full-model-extension", panel),
                            "replicates": 1000, "confidence": .95}, "sets": {}}
    dense = {}
    for i, name in enumerate(refit.SETS):
        r = rng.normal(size=i + 3)
        vectors, methods = {}, {}
        for method in refit.METHODS:
            variants = 20 if method == "shuffled" else 1
            g = rng.normal(size=(variants, 64, len(r))) + r
            if method == "shuffled":
                g *= np.linspace(.1, 3., variants)[:, None, None]
            if panel == "discovery" and method == "snis" and i == 0:
                g[:] = 0
            if method == "known_t" and i == 1:
                g[:] = -r
            norm2 = np.square(g).sum(-1).mean(0)
            dot = (g @ r).mean(0)
            methods[method] = {"per_batch": [{"batch": b, "gradient_norm2": float(q),
                                               "gradient_dot_reference": float(d)}
                                              for b, (q, d) in enumerate(zip(norm2, dot))]}
            vectors[method] = g
        result["sets"][name] = {"reference_norm2": float(r @ r), "methods": methods}
        dense[name] = (r, vectors)
    return result, dense


def test_separate_published_fit_and_paired_confirmation_agree_with_dense_vectors(tmp_path):
    d, dense_d = synthetic("discovery", 154)
    c, dense_c = synthetic("confirmation", 361)
    discovery, confirmation = tmp_path / "discovery.json", tmp_path / "confirmation.json"
    scales, output = tmp_path / "refit-scales.json", tmp_path / "refit-summary.json"
    discovery.write_text(json.dumps(d))
    fit = refit.fit(discovery, scales)
    assert not confirmation.exists()
    assert fit == refit.fit(discovery, scales)
    confirmation.write_text(json.dumps(c))
    result = refit.apply(discovery, scales, confirmation, output)
    assert result == json.loads(output.read_bytes())
    assert result["label"] == "scale refit on each parameter set, exploratory"
    assert result["discovery_scales_sha256"] == hashlib.sha256(scales.read_bytes()).hexdigest()
    assert result["confirmation_summary_sha256"] == hashlib.sha256(confirmation.read_bytes()).hexdigest()
    assert result["discovery_summary_sha256"] == hashlib.sha256(discovery.read_bytes()).hexdigest()
    draws = np.random.default_rng(mechanism.derived_seed(62305, "full-model-extension", "confirmation")
                                 ).integers(64, size=(1000, 64))
    for name in refit.SETS:
        r0, g0 = dense_d[name]
        r1, g1 = dense_c[name]
        actual = result["parameter_sets"][name]
        losses = {}
        for m in refit.METHODS:
            expected = mechanism.fit_scalar(g0[m], r0)
            np.testing.assert_allclose(fit["scales"][name][m], expected, rtol=1e-13)
            np.testing.assert_allclose(fit["discovery_fit"][name][m]["scaled_error"],
                                       mechanism.batch_error(g0[m], r0, expected), rtol=1e-13)
            losses[m] = np.square(expected * g1[m] - r1).sum(-1).mean(0)
            row = actual["methods"][m]
            np.testing.assert_allclose(row["scaled_error"], losses[m].mean(), rtol=1e-13)
            np.testing.assert_allclose(row["ci95"], np.quantile(losses[m][draws].mean(1), [.025, .975]), rtol=1e-13)
        for m in ("count", "shuffled"):
            diff = losses[m] - losses["assigned"]
            row = actual["contrasts"][f"{m}_minus_assigned"]
            np.testing.assert_allclose(row["difference"], diff.mean(), atol=1e-14)
            np.testing.assert_allclose(row["ci95"], np.quantile(diff[draws].mean(1), [.025, .975]), atol=1e-14)
    assert fit["scales"][refit.SETS[0]]["snis"] == 0
    assert fit["scales"][refit.SETS[1]]["known_t"] == 0
    r0, v = dense_d["all"]
    assert abs(fit["scales"]["all"]["shuffled"] - mechanism.fit_scalar(v["shuffled"].mean(0)[None], r0)) > .02


def test_apply_validates_preserved_discovery_before_opening_confirmation(tmp_path):
    summary, _ = synthetic("discovery", 22)
    source, scales = tmp_path / "source.json", tmp_path / "scales.json"
    source.write_text(json.dumps(summary))
    record = refit.fit(source, scales)
    record["scales"]["all"]["count"] += .01
    scales.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="does not match its source"):
        refit.apply(source, scales, tmp_path / "not-opened", tmp_path / "output")
    with pytest.raises(FileExistsError, match="existing record differs"):
        refit.fit(source, scales)
    assert not (tmp_path / "output").exists()


def test_zero_reference_and_invalid_summary_moments():
    summary, _ = synthetic("discovery", 912)
    subset = summary["sets"]["all"]
    subset["reference_norm2"] = 0
    for method in subset["methods"].values():
        for row in method["per_batch"]:
            row["gradient_dot_reference"] = 0
    fit = refit.fit_summary(summary, "synthetic")
    assert set(fit["scales"]["all"].values()) == {0}
    subset["methods"]["count"]["per_batch"][0]["gradient_dot_reference"] = 1
    with pytest.raises(ValueError, match="zero reference"):
        refit.fit_summary(summary, "synthetic")
    subset["reference_norm2"] = 1
    subset["methods"]["count"]["per_batch"][0]["gradient_dot_reference"] = 1e10
    with pytest.raises(ValueError, match="Cauchy-Schwarz"):
        refit.fit_summary(summary, "synthetic")
    summary["rms_validation"]["batches_checked"].pop()
    with pytest.raises(ValueError, match="verified 64-batch"):
        refit.fit_summary(summary, "synthetic")
