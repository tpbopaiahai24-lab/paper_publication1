"""Threshold rules based on order statistics of the positive-class (malignant) scores.

A patient is flagged when score >= threshold. With n calibration positives and k allowed misses the threshold is
the (k+1)-th smallest positive score. If calibration and future positives are exchangeable and scores have no ties,
the sensitivity of that threshold in the population follows Beta(n-k, k+1), whatever the model.
Ties can only raise sensitivity.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy import stats

RULES = ("empirical", "conformal", "assured")


def _check(n: int, target: float, delta: float = 0.05):
    if n < 1:
        raise ValueError("At least one calibration positive is needed.")
    if not 0 < target < 1:
        raise ValueError("target must be between 0 and 1.")
    if not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1.")


def shifted_target(target: float, margin: float = 0.0) -> Optional[float]:
    """Target to assure on calibration patients so that `target` still holds after a shift of at most `margin`.

    `margin` bounds sup_t [F_future(t) - F_calibration(t)], the one-sided Kolmogorov distance between the score
    distributions of future and calibration cancers. Sensitivity then falls by at most `margin` at every threshold.
    None when target + margin >= 1: no number of cancers is enough."""
    if margin < 0:
        raise ValueError("margin must not be negative.")
    s = target + margin
    return s if s < 1 - 1e-12 else None


def allowed_misses(n: int, target: float, rule: str = "assured", delta: float = 0.05, margin: float = 0.0) -> Optional[int]:
    """Largest number of missed calibration positives a rule permits; None if the rule is infeasible at this n."""
    _check(n, target, delta)
    target = shifted_target(target, margin)
    if target is None:
        return None
    a = 1.0 - target
    eps = 1e-9                       # guards against 0.05*160 = 7.999...
    if rule == "empirical":
        return int(math.floor(n * a + eps))
    if rule == "conformal":          # E[sensitivity] = 1-(k+1)/(n+1) >= target
        k = int(math.floor((n + 1) * a + eps)) - 1
        return k if k >= 0 else None
    if rule == "assured":            # P(sensitivity < target) = P(Bin(n, a) <= k) <= delta
        ks = np.arange(0, n + 1)
        ok = np.flatnonzero(stats.binom.cdf(ks, n, a) <= delta)
        return int(ok[-1]) if len(ok) else None
    raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")


def min_positives(target: float, delta: float = 0.05, misses: int = 0, margin: float = 0.0) -> Optional[int]:
    """Smallest number of calibration positives with which `misses` misses still assure the target (None: impossible)."""
    _check(1, target, delta)
    target = shifted_target(target, margin)
    if target is None:
        return None
    n = misses + 1
    while stats.binom.cdf(misses, n, 1 - target) > delta:
        n += 1
    return n


def attainment_distribution(n: int, k: int):
    """Distribution of the true sensitivity of the threshold (exchangeable, tie-free scores)."""
    return stats.beta(n - k, k + 1)


def assurance_probability(n: int, k: int, target: float) -> float:
    """Probability that the true sensitivity is at least `target`."""
    return float(1.0 - stats.binom.cdf(k, n, 1.0 - target))


def missed_distribution(n: int, k: int, m: int):
    """Distribution of the number missed among m new positives (beta-binomial)."""
    return stats.betabinom(m, k + 1, n - k)


def select_threshold(positive_scores, target: float = 0.95, rule: str = "assured", delta: float = 0.05, margin: float = 0.0) -> float:
    """Threshold for `score >= threshold`; -inf (flag everyone) when the rule is infeasible."""
    s = np.sort(np.asarray(positive_scores, dtype=float))
    if not np.isfinite(s).all():
        raise ValueError("Scores must be finite.")
    k = allowed_misses(len(s), target, rule, delta, margin)
    return float("-inf") if k is None else float(s[k])


def shift_distance(calibration_scores, future_scores) -> float:
    """Observed one-sided Kolmogorov distance: the largest loss of sensitivity at any common threshold."""
    a, b = np.sort(np.asarray(calibration_scores, float)), np.sort(np.asarray(future_scores, float))
    t = np.concatenate([a, b])
    return float(max(0.0, (np.searchsorted(b, t, "right") / len(b) - np.searchsorted(a, t, "right") / len(a)).max()))
