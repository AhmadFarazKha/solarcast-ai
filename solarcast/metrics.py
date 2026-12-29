"""Forecast evaluation metrics (stdlib only)."""
import math


def mae(actual, predicted):
    return sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual)


def rmse(actual, predicted):
    return math.sqrt(sum((a - p) ** 2 for a, p in zip(actual, predicted))
                     / len(actual))


def mape(actual, predicted, min_actual=0.2):
    """Mean absolute percentage error over hours generating > min_actual kW.

    Night/tiny-output hours are excluded -- a percentage error at 0.01 kW is
    meaningless for a household deciding when to run a washing machine.
    """
    pairs = [(a, p) for a, p in zip(actual, predicted) if a > min_actual]
    if not pairs:
        return float("nan")
    return 100.0 * sum(abs(a - p) / a for a, p in pairs) / len(pairs)


def r2(actual, predicted):
    mean = sum(actual) / len(actual)
    ss_tot = sum((a - mean) ** 2 for a in actual)
    ss_res = sum((a - p) ** 2 for a, p in zip(actual, predicted))
    return 1.0 - ss_res / ss_tot if ss_tot else float("nan")


def skill_score(model_rmse, baseline_rmse):
    """1 - RMSE_model/RMSE_baseline; >0 beats the baseline."""
    return 1.0 - model_rmse / baseline_rmse


def interval_coverage(actual, lower, upper):
    inside = sum(1 for a, lo, hi in zip(actual, lower, upper)
                 if lo <= a <= hi)
    return inside / len(actual)


def quantile(values, q):
    """Linear-interpolation quantile, q in [0, 1]."""
    if not values:
        raise ValueError("quantile of empty sequence")
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac
