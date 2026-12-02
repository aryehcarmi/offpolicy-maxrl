"""Split published full-model batch errors using the saved 64-batch moments."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


EXTENSION = Path(__file__).resolve().parents[1] / "results/mechanism/full-model/extension"
PANELS = ("discovery", "confirmation")
PARAMETER_SETS = ("all", "final_rmsnorm", "attention", "mlp")
METHODS = ("count", "snis", "uncorrected", "assigned", "shuffled", "difficulty", "known_t")
FIELDS = (
    "panel", "parameter_set", "method", "scale", "batch_error", "average_error",
    "scatter", "scatter_share", "average_length_ratio", "cosine_of_mean",
    "mean_batch_alignment", "alignment_ci_low", "alignment_ci_high",
)


def split_errors(norm2, dot_reference, reference_norm2, cosine_of_mean, scale=1.0):
    """Recover the squared norm of the mean update and split squared error at one scale."""
    mean_norm2 = float(np.mean(norm2))
    mean_dot = float(np.mean(dot_reference))
    if reference_norm2 <= 0 or cosine_of_mean == 0 or scale <= 0:
        raise ValueError("Mean length recovery requires positive reference norm and scale, and nonzero cosine")
    mean_gradient_norm2 = (mean_dot / (cosine_of_mean * math.sqrt(reference_norm2))) ** 2
    batch_error = scale**2 * mean_norm2 - 2 * scale * mean_dot + reference_norm2
    average_error = scale**2 * mean_gradient_norm2 - 2 * scale * mean_dot + reference_norm2
    scatter = scale**2 * (mean_norm2 - mean_gradient_norm2)
    return {
        "batch_error": batch_error, "average_error": average_error, "scatter": scatter,
        "scatter_share": scatter / batch_error if batch_error else None,
        "average_length_ratio": scale * math.sqrt(mean_gradient_norm2 / reference_norm2),
        "cosine_of_mean": cosine_of_mean,
    }


def check_error(computed, published, label):
    if not all(map(math.isfinite, (computed, published))) or abs(computed - published) > 1e-6 * abs(published):
        raise ValueError(f"{label}: computed {computed!r}, published {published!r}")


def alignment_estimate(per_batch, draws):
    low, high = np.quantile(per_batch[draws].mean(axis=1), [0.025, 0.975])
    return {
        "mean_batch_alignment": float(per_batch.mean()),
        "alignment_ci_low": float(low), "alignment_ci_high": float(high),
    }


def report_rows():
    summaries = {panel: json.loads((EXTENSION / panel / "summary.json").read_bytes()) for panel in PANELS}
    refit = json.loads((EXTENSION / "discovery/refit-scales.json").read_bytes())
    confirmation = json.loads((EXTENSION / "confirmation/refit-summary.json").read_bytes())
    rows = []
    for panel, summary in summaries.items():
        batches = summary["batches"]
        bootstrap = summary["bootstrap"]
        if batches != list(range(64)) or bootstrap["replicates"] != 1000 or bootstrap["confidence"] != 0.95:
            raise ValueError(f"Unexpected extension batch or resampling specification for {panel}")
        # One panel-specific draw matrix is shared by all methods, sets, and paired differences.
        draws = np.random.default_rng(bootstrap["seed"]).integers(64, size=(1000, 64))
        for name in PARAMETER_SETS:
            subset = summary["sets"][name]
            r2 = subset["reference_norm2"]
            group = {"panel": panel, "parameter_set": name}
            alignments = {}
            for method in METHODS:
                saved = subset["methods"][method]
                moments = saved["per_batch"]
                if [b["batch"] for b in moments] != batches:
                    raise ValueError(f"Unpaired batch IDs for {panel}/{name}/{method}")
                n = np.array([b["gradient_norm2"] for b in moments])
                d = np.array([b["gradient_dot_reference"] for b in moments])
                raw = float(n.mean() - 2 * d.mean() + r2)
                label = f"{panel}/{name}/{method}"
                check_error(raw, saved["raw_batch_error"], f"{label} raw")
                base = {**group, "method": method, "scale": "raw"}
                if method == "shuffled":
                    rows.append({**base, "batch_error": raw})
                    continue

                if r2 <= 0 or np.any(n <= 0):
                    raise ValueError(f"Undefined per-batch alignment for {label}")
                alignments[method] = d / np.sqrt(n * r2)
                base.update(alignment_estimate(alignments[method], draws))
                cosine = saved["cosine_of_mean"]
                rows.append({**base, **split_errors(n, d, r2, cosine)})
                scale = refit["scales"][name][method]
                scaled = split_errors(n, d, r2, cosine, scale)
                if panel == "confirmation":
                    published = confirmation["parameter_sets"][name]["methods"][method]
                    if scale != published["scale"]:
                        raise ValueError(f"{label} used a different published scale")
                    check_error(scaled["batch_error"], published["scaled_error"], f"{label} refit")
                rows.append({**base, **scaled, "scale": scale})

            for comparator in ("count", "uncorrected"):
                delta = alignments["assigned"] - alignments[comparator]
                rows.append({**group, "method": f"assigned_minus_{comparator}", "scale": "raw",
                             **alignment_estimate(delta, draws)})
    return [dict.fromkeys(FIELDS) | row for row in rows]

def render_readme(rows):
    """Render the two requested parameter sets; the CSV retains all four."""
    labels = {
        "count": "Count", "snis": "SNIS", "uncorrected": "Uncorrected",
        "assigned": "Assigned", "shuffled": "Shuffled", "difficulty": "Difficulty only",
        "known_t": "Known t (benchmark)", "assigned_minus_count": "Assigned minus Count",
        "assigned_minus_uncorrected": "Assigned minus Uncorrected",
    }
    introduction = r"""# Batch scatter and error of the average update

This descriptive analysis was added on 2 December 2026, after the results had been read. It splits the induced-drift extension's squared batch error over all 64 candidate batches on each panel. The tables cover all parameters and the final RMSNorm gain. The CSV also includes attention and MLP. [All parameter sets and full-precision values](split.csv)

## How the split was calculated

For each method, let $g_b$ be candidate batch $b$'s update, $R$ the mean of the 64 fresh reference batches and $R^2=\|R\|^2$. The saved batch moments are $n_b=\|g_b\|^2$ and $d_b=\langle g_b,R\rangle$. Write $N=\operatorname{mean}_b n_b$, $D=\operatorname{mean}_b d_b$ and $\bar g=\operatorname{mean}_b g_b$. The extension computes $c$ (its `cosine_of_mean`) as the cosine of $\bar g$ with $R$, using equal weights across all 64 candidate batches. [Cosine and bootstrap implementation](../../../../../src/maxrl/full_model_bootstrap.py)

The squared length of the average update is $G^2=\|\bar g\|^2=(D/(c\sqrt{R^2}))^2$. At the raw scale, batch error is $N-2D+R^2$, error of the average update is $G^2-2D+R^2$, and scatter is $N-G^2$. Scatter plus error of the average update equals batch error.

At a saved discovery refit scale $s$, batch error is $s^2N-2sD+R^2$, error of the average update is $s^2G^2-2sD+R^2$, and scatter is $s^2(N-G^2)$. Scatter share divides scatter by batch error. The mean length ratio is $\sqrt{G^2/R^2}$ at the raw scale and $s\sqrt{G^2/R^2}$ at the positive refit scales. Shuffled's saved moments average over permutations, so only its raw batch error is reported. [Discovery moments](../discovery/summary.json) · [Confirmation moments](../confirmation/summary.json) · [Discovery refit scales](../discovery/refit-scales.json) · [Confirmation refit errors](../confirmation/refit-summary.json)

The error split has no intervals. Recomputing the squared length of a resampled mean would require inner products between batches, which the published summaries did not save. The reference estimates the Fresh update from 64 fresh batches. Error of the average update includes sampling noise from both averages. In expectation, this gives an upper bound on the systematic part of the error. The scatter share is correspondingly a lower-bound estimate of the noise share.

Per-batch alignment is $a_b=d_b/\sqrt{n_b R^2}$. Its mean and the paired differences use the extension's 1,000 resamples of the 64 candidate batches with replacement, using the original seed for each panel and the same batch indices across methods. The 95% percentile intervals are conditional on the reference and the multipliers. Positive scaling leaves both cosines unchanged, so each is shown once. We describe lower scatter without a resolved gain in alignment as reducing noise. When the paired alignment interval includes zero, direction is “not resolved”."""
    lines = [introduction]
    for panel in ("discovery", "confirmation"):
        lines.extend(["", f"## {panel.capitalize()}"])
        for parameter_set, title in (("all", "All parameters"), ("final_rmsnorm", "Final RMSNorm gain")):
            subset = [r for r in rows if r["panel"] == panel and r["parameter_set"] == parameter_set]
            lines.extend(["", f"### {title}", "", "| Method | Scale | Batch error | Error of average update | "
                          "Scatter | Scatter share | Mean length ratio |", "|---|---:|---:|---:|---:|---:|---:|"])
            for row in subset:
                if row["batch_error"] is None:
                    continue
                scale = row["scale"]
                cells = [labels[row["method"]], "raw" if scale == "raw" else f"{scale:.7g}",
                         f"{row['batch_error']:.7g}"]
                for field in ("average_error", "scatter", "scatter_share", "average_length_ratio"):
                    value = row[field]
                    fmt = ".2%" if field == "scatter_share" else ".7g"
                    cells.append("—" if value is None else format(value, fmt))
                lines.append("| " + " | ".join(cells) + " |")
            lines.extend(["", "| Method or paired difference | Cosine of average update | "
                          "Mean batch alignment | 95% interval |", "|---|---:|---:|---:|"])
            for row in subset:
                if row["scale"] != "raw" or row["mean_batch_alignment"] is None:
                    continue
                cosine = row["cosine_of_mean"]
                cells = [labels[row["method"]], "—" if cosine is None else f"{cosine:.6f}",
                         f"{row['mean_batch_alignment']:.6f}",
                         f"[{row['alignment_ci_low']:.6f}, {row['alignment_ci_high']:.6f}]"]
                lines.append("| " + " | ".join(cells) + " |")
            if panel == "confirmation" and parameter_set == "all":
                lines.extend(["", "Mean batch alignment falls as scatter rises, so a higher value does not by "
                              "itself show that the average update points in a better direction. The cosine of "
                              "the average update is 0.894 for Count and 0.918 for Assigned on discovery, and "
                              "0.880 and 0.881 on confirmation; these have no intervals."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EXTENSION / "split", help="new report directory")
    out = parser.parse_args().out
    rows = report_rows()
    if out.exists():
        raise FileExistsError(f"{out} already exists; use --out to write a separate copy")
    with TemporaryDirectory(dir=out.parent) as scratch:
        report = Path(scratch) / "split"
        report.mkdir()
        with (report / "split.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (report / "README.md").write_text(render_readme(rows), encoding="utf-8")
        report.rename(out)


if __name__ == "__main__":
    main()
