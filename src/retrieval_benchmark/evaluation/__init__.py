"""Evaluation: IR metrics, system metrics, and runners."""

from retrieval_benchmark.evaluation.metrics.base import metric_registry, get_metric, evaluate
from retrieval_benchmark.evaluation.system_metrics import compute_system_metrics

# Side-effect imports register all metric plugins
from retrieval_benchmark.evaluation.metrics import recall as _recall  # noqa: F401
from retrieval_benchmark.evaluation.metrics import mrr as _mrr  # noqa: F401
from retrieval_benchmark.evaluation.metrics import precision as _precision  # noqa: F401
from retrieval_benchmark.evaluation.metrics import map as _map  # noqa: F401
from retrieval_benchmark.evaluation.metrics import ndcg as _ndcg  # noqa: F401
from retrieval_benchmark.evaluation.metrics import hit_rate as _hit_rate  # noqa: F401

__all__ = [
    "metric_registry",
    "get_metric",
    "evaluate",
    "compute_system_metrics",
]
