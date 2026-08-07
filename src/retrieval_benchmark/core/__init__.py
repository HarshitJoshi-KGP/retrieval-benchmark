"""Core abstractions: protocols, registries, result models, and exceptions."""

from retrieval_benchmark.core.exceptions import (
    RetrievalBenchmarkError,
    ConfigurationError,
    DatasetError,
    EmbeddingError,
    IndexError,
    RetrievalError,
    MetricError,
    ExperimentError,
)
from retrieval_benchmark.core.registry import Registry
from retrieval_benchmark.core.result import (
    RankedDocument,
    QueryResult,
    RetrievalResult,
    MetricResult,
    SystemMetrics,
    ExperimentResult,
)

__all__ = [
    "RetrievalBenchmarkError",
    "ConfigurationError",
    "DatasetError",
    "EmbeddingError",
    "IndexError",
    "RetrievalError",
    "MetricError",
    "ExperimentError",
    "Registry",
    "RankedDocument",
    "QueryResult",
    "RetrievalResult",
    "MetricResult",
    "SystemMetrics",
    "ExperimentResult",
]
