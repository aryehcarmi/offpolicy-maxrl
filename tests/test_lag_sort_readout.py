import csv
from dataclasses import asdict
import hashlib
import json
import math
from statistics import fmean
from types import SimpleNamespace

import pytest

from maxrl.lag_data import MODEL_REVISION, stable_json
from maxrl.lag_engine import RunManifest
from maxrl.lag_sort import LABELS, make_splits
from scripts.lag_sort_readout import ValidationPoint, audit_scores, build, endpoint_table, learning_curve, validate_snapshot


def test_sorting_readout_binds_policy_and_panel_and_uses_strict_thresholds():
    manifest = SimpleNamespace(key="abc")
    labels = {"x":"B", "y":"C", "z":"A", "w":"A"}
    values = {"y":.90001, "w":.90, "x":.01, "z":.00999}
    rows = [dict(puzzle_id=key, size=3, pass1=p, pass8=1 - (1 - p)**8) for key, p in values.items()]
    doc = dict(step=0, checkpoint_id=f"Qwen/Qwen3-0.6B@{MODEL_REVISION}", rows=rows,
               pass1=fmean(values.values()), pass8=fmean(r["pass8"] for r in rows))
    scores = validate_snapshot(doc, manifest, 0, labels)
    means, low, high, c = audit_scores(scores, labels)
    assert means == {"A": fmean([.00999, .90]), "B":.01, "C":.90001}
    assert low == 1 and high == c == {"y"}
    with pytest.raises(ValueError, match="checkpoint"):
        validate_snapshot(doc, manifest, 64, labels)
    with pytest.raises(ValueError, match="validation panel"):
        validate_snapshot(doc, manifest, 0, {**labels, "unrelated":"C"})
    for row in rows:
        row["pass8"] = row["pass1"]
    with pytest.raises(ValueError, match="exact per-puzzle"):
        validate_snapshot({**doc, "pass8":doc["pass1"]}, manifest, 0, labels)


def test_endpoint_table_never_substitutes_a_partial_export():
    table = endpoint_table([201], {(201, "C", 48): (.50, .90, 1, 2), (201, "SNIS", 64): (.33, .57, 3, 4)})
    assert len(table.splitlines()) == 8
    assert "| 201 | Count | 64 | Pending | — | — | — | — |" in table
    assert "| 201 | SNIS | 64 | Available | 33.00% | 57.00% | 3 | 4 |" in table


def test_sample_curves_use_each_exports_response_counter_and_keep_gaps():
    curves = {(201, arm, step): ValidationPoint(.33, .62, 0, 0, samples)
              for arm, at16, at48 in (("C", 4096, 12288), ("M-match", 19456, 60416))
              for step, samples in ((0, 0), (16, at16), (48, at48))}
    for arm, expected_at16 in (("C", 4096), ("M-match", 19456)):
        samples, p1, p8 = learning_curve(curves, 201, arm, True)
        updates, by_update1, by_update8 = learning_curve(curves, 201, arm, False)
        assert samples[:2] == [0, expected_at16] and updates[:2] == [0, 16]
        assert all(math.isnan(series[2]) for series in (updates, samples, p1, p8))
        assert p1[3] == by_update1[3] == .33 and p8[3] == by_update8[3] == .62
    curves[201, "M-match", 48] = ValidationPoint(.33, .62, 0, 0, 4096)
    with pytest.raises(ValueError, match="counter did not advance"):
        learning_curve(curves, 201, "M-match", True)


def test_build_writes_label_residual_and_both_pages_with_one_decimal_for_pass1(tmp_path, monkeypatch):
    from matplotlib.backends.backend_pdf import PdfPages

    panel = make_splits(3)["validation"]
    manifest = RunManifest("sorting", "C", 201, "a" * 40, {})
    job = "sort-201-C"
    def save(relative, data):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    save("controller/selected.json", {"jobs": [dict(task="sorting", arm="C", seed=201, id=job, lr=None)]})
    save(f"manifests/{job}.json", asdict(manifest))
    digest = hashlib.sha256(stable_json([p.numbers for p in panel])).hexdigest()
    save("jobs/sort-calibrate/calibration.json", {"length": 3, "split_sha256": {"validation": digest}})
    for step, a_mean in [(0, .25), (16, .250003), (32, .24)]:
        means = {"A": a_mean, "B": .25, "C": .5}
        rows = []
        for puzzle in panel:
            median = sorted(puzzle.numbers)[1]
            p = means[LABELS[puzzle.numbers.index(median)]]
            rows.append(dict(puzzle_id=puzzle.puzzle_id, size=3, pass1=p, pass8=1-(1-p)**8))
        checkpoint = f"lag-window-v1/{manifest.key}/step-{step:06}" if step else f"Qwen/Qwen3-0.6B@{MODEL_REVISION}"
        save(f"jobs/{job}/validation/{step:06}.json",
             dict(step=step, checkpoint_id=checkpoint, responses=step*256, rows=rows,
                  pass1=fmean(r["pass1"] for r in rows), pass8=fmean(r["pass8"] for r in rows)))

    pages = []
    savefig = PdfPages.savefig
    def capture_page(pdf, fig, **kwargs):
        left, right = (ax.yaxis.get_major_formatter() for ax in fig.axes)
        pages.append((fig.texts[0].get_text(), left(.315), right(.75)))
        return savefig(pdf, fig, **kwargs)
    monkeypatch.setattr(PdfPages, "savefig", capture_page)
    output = build(tmp_path)
    with (output / "per-label.csv").open() as stream:
        residuals = {int(r["update"]): float(r["median_abc_sum_minus_100_pp"]) for r in csv.DictReader(stream)}
    assert residuals == pytest.approx({0: 0, 16: .0003, 32: -1.0})
    assert pages == [("Sorting validation by training update", "31.5%", "75%"),
                     ("Sorting validation by training samples", "31.5%", "75%")]
    assert (output / "sorting-validation-combined.pdf").stat().st_size > 0
