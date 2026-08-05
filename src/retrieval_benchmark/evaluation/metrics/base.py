"""Metric plugin interface and registry."""

from __future__ import annotations

from typing import Any, Callable

from retrieval_benchmark.core.exceptions import ConfigurationError, MetricError
from retrieval_benchmark.core.registry import Registry
from retrieval_benchmark.core.result import MetricResult, QueryResult
from retrieval_benchmark.data.base import Qrels
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)

MetricFactory = Callable[..., Any]
metric_registry: Registry[MetricFactory] = Registry("metric")


def register_metric(name: str) -> Callable[[MetricFactory], MetricFactory]:
    return metric_registry.register(name)


def get_metric(name: str, **kwargs: Any) -> Any:
    if not metric_registry.contains(name):
        available = ", ".join(metric_registry.keys()) or "(none)"
        raise ConfigurationError(f"Unknown metric '{name}'. Available: {available}")
    factory = metric_registry.get(name)
    try:
        return factory(**kwargs)
    except Exception as exc:
        raise MetricError(f"Failed to create metric '{name}': {exc}") from exc


def evaluate(
    query_results: list[QueryResult],
    qrels: Qrels,
    metric_names: list[str] | None = None,
) -> list[MetricResult]:
    """Run a set of registered metrics and return their results."""
    if metric_names is None:
        metric_names = metric_registry.keys()
    results: list[MetricResult] = []
    for name in metric_names:
        metric = get_metric(name)
        results.append(metric.compute(query_results, qrels))
    return results
