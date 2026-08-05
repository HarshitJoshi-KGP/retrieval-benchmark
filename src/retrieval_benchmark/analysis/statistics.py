"""Statistical analysis utilities for publication-quality reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class MeanStd:
    mean: float
    std: float
    n: int


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    mean: float
    lower: float
    upper: float
    level: float
    n_bootstrap: int


@dataclass(frozen=True, slots=True)
class SignificanceResult:
    statistic: float
    p_value: float
    significant: bool
    test_name: str
    alpha: float


def mean_std(values: Sequence[float]) -> MeanStd:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return MeanStd(mean=0.0, std=0.0, n=0)
    return MeanStd(mean=float(np.mean(arr)), std=float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, n=int(arr.size))


def bootstrap_ci(
    values: Sequence[float],
    *,
    level: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
    statistic: str = "mean",
) -> ConfidenceInterval:
    """Bootstrap confidence interval for the mean (or median).

    Uses the percentile method.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return ConfidenceInterval(mean=0.0, lower=0.0, upper=0.0, level=level, n_bootstrap=0)

    rng = np.random.RandomState(seed)
    stat_fn = np.mean if statistic == "mean" else np.median
    observed = float(stat_fn(arr))

    boot = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        boot[i] = stat_fn(sample)

    alpha = 1 - level
    lower = float(np.percentile(boot, 100 * alpha / 2))
    upper = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return ConfidenceInterval(
        mean=observed, lower=lower, upper=upper, level=level, n_bootstrap=n_bootstrap
    )


def paired_ttest(
    a: Sequence[float],
    b: Sequence[float],
    *,
    alpha: float = 0.05,
) -> SignificanceResult:
    """Two-sided paired t-test.

    Uses scipy if available; otherwise a pure-NumPy implementation.
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("Paired arrays must have the same shape")
    if x.size < 2:
        return SignificanceResult(
            statistic=0.0, p_value=1.0, significant=False, test_name="paired_t", alpha=alpha
        )

    try:
        from scipy import stats
        stat, p = stats.ttest_rel(x, y)
        return SignificanceResult(
            statistic=float(stat),
            p_value=float(p),
            significant=bool(p < alpha),
            test_name="paired_t",
            alpha=alpha,
        )
    except ImportError:
        # Pure NumPy fallback
        d = x - y
        mean_d = np.mean(d)
        std_d = np.std(d, ddof=1)
        n = d.size
        if std_d == 0:
            p = 0.0 if mean_d != 0 else 1.0
            return SignificanceResult(
                statistic=0.0 if mean_d == 0 else float("inf"),
                p_value=p,
                significant=bool(p < alpha),
                test_name="paired_t_numpy",
                alpha=alpha,
            )
        t = mean_d / (std_d / np.sqrt(n))
        # Approximate two-sided p-value via normal (reasonable for n > ~30)
        # For small n this is approximate; scipy is preferred.
        from math import erfc, sqrt
        p = float(erfc(abs(t) / sqrt(2)))
        return SignificanceResult(
            statistic=float(t),
            p_value=p,
            significant=bool(p < alpha),
            test_name="paired_t_numpy",
            alpha=alpha,
        )


def wilcoxon_signed_rank(
    a: Sequence[float],
    b: Sequence[float],
    *,
    alpha: float = 0.05,
) -> SignificanceResult:
    """Wilcoxon signed-rank test (requires scipy).

    Falls back to a message result if scipy is unavailable.
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("Paired arrays must have the same shape")

    try:
        from scipy import stats
        # zero_method='wilcox', alternative='two-sided'
        stat, p = stats.wilcoxon(x, y)
        return SignificanceResult(
            statistic=float(stat),
            p_value=float(p),
            significant=bool(p < alpha),
            test_name="wilcoxon",
            alpha=alpha,
        )
    except ImportError:
        return SignificanceResult(
            statistic=0.0,
            p_value=1.0,
            significant=False,
            test_name="wilcoxon_unavailable",
            alpha=alpha,
        )
    except ValueError:
        # e.g. all differences zero
        return SignificanceResult(
            statistic=0.0,
            p_value=1.0,
            significant=False,
            test_name="wilcoxon",
            alpha=alpha,
        )
