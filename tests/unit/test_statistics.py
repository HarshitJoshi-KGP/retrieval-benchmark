"""Unit tests for statistical analysis helpers."""

import numpy as np

from retrieval_benchmark.analysis.statistics import (
    bootstrap_ci,
    mean_std,
    paired_ttest,
    wilcoxon_signed_rank,
)


def test_mean_std():
    r = mean_std([1.0, 2.0, 3.0, 4.0, 5.0])
    assert abs(r.mean - 3.0) < 1e-9
    assert r.n == 5
    assert r.std > 0


def test_bootstrap_ci_contains_mean():
    values = list(np.random.RandomState(0).randn(50) + 1.0)
    ci = bootstrap_ci(values, level=0.95, n_bootstrap=500, seed=0)
    assert ci.lower <= ci.mean <= ci.upper
    assert ci.level == 0.95


def test_paired_ttest_identical():
    a = [0.5, 0.6, 0.7, 0.8]
    result = paired_ttest(a, a)
    # scipy returns nan when all differences are zero; treat as not significant
    assert result.significant is False
    assert result.p_value != result.p_value or result.p_value > 0.05  # nan or high p


def test_paired_ttest_different():
    a = [0.9, 0.85, 0.88, 0.92, 0.87]
    b = [0.3, 0.25, 0.28, 0.32, 0.27]
    result = paired_ttest(a, b, alpha=0.05)
    assert result.p_value < 0.05
    assert result.significant


def test_wilcoxon_runs():
    a = [0.9, 0.85, 0.88, 0.92, 0.87, 0.91]
    b = [0.3, 0.25, 0.28, 0.32, 0.27, 0.31]
    result = wilcoxon_signed_rank(a, b)
    # Either significant (scipy present) or unavailable
    assert result.test_name in ("wilcoxon", "wilcoxon_unavailable")
