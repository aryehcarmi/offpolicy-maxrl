"""Raw and effective success weights, observed after the pinned SGD update."""
import math

import numpy as np

from tools.exploratory_count.diagnostics import instrument


def weight_summary(logs):
    """Summarize weights on their original scale, preserving logs past overflow."""
    names = ("min", "mean", "median", "p99", "max")
    if not len(logs):
        missing = dict.fromkeys(names)
        return {**missing, "ess": 0.0}, missing
    logs = np.sort(np.asarray(logs, dtype=np.float64))
    if not np.isfinite(logs).all():
        raise FloatingPointError("Nonfinite successful log importance weight")
    scaled = np.exp(logs - logs[-1])
    total = float(scaled.sum())
    ess = total * total / float(scaled @ scaled)

    def log_quantile(q):
        index = (len(logs) - 1) * q
        lower = math.floor(index)
        fraction = index - lower
        if fraction == 0:
            return float(logs[lower])
        return float(np.logaddexp(logs[lower] + math.log1p(-fraction),
                                  logs[lower + 1] + math.log(fraction)))

    values = dict(zip(names, (float(logs[0]), float(logs[-1]) + math.log(total / len(logs)),
                              log_quantile(.5), log_quantile(.99), float(logs[-1])), strict=True))
    weights = {}
    for key, log in values.items():
        try:
            weights[key] = math.exp(log)
        except OverflowError:
            weights[key] = None
    return {**weights, "ess": ess}, values


def successful_weights(groups, log_weights, method):
    from maxrl.estimators import CAP

    rewards = [row.reward for group in groups for row in group]
    logs = np.asarray([w for w, reward in zip(log_weights, rewards, strict=True) if reward],
                      dtype=np.float64)
    raw, raw_logs = weight_summary(logs)
    if method == "count_cap":
        if CAP != 2.0:
            raise ValueError("Expected the pinned Count cap of 2")
        threshold = math.log(CAP)
        clipped = int(np.count_nonzero(logs > threshold))
        used, used_logs = weight_summary(np.minimum(logs, threshold))
    else:
        clipped, used, used_logs = 0, raw, raw_logs
    return dict(cap=CAP if method == "count_cap" else None, successful_weights_clipped=clipped,
                successful_weights_raw=raw, successful_weights_used=used,
                successful_log_weights_raw=raw_logs, successful_log_weights_used=used_logs)


def instrument_weights(output, *, method):
    if method not in {"count", "count_cap"}:
        raise ValueError("Expected Count or capped Count")
    return instrument(output, expected_method=method, extra=successful_weights)
