"""Retrieval System Benchmarking & Scaling Study.

A research-grade framework for comparing sparse, dense, and hybrid
retrieval methods across corpus scales with rigorous evaluation,
system metrics, and reproducibility guarantees.
"""

__version__ = "0.1.0"
__author__ = "Retrieval Benchmark Contributors"

from retrieval_benchmark.core.exceptions import (
    RetrievalBenchmarkError,
    ConfigurationError,
    DatasetError,
    EmbeddingError,
    IndexError,
    RetrievalError,
    MetricError,
)

__all__ = [
    "__version__",
    "RetrievalBenchmarkError",
    "ConfigurationError",
    "DatasetError",
    "EmbeddingError",
    "IndexError",
    "RetrievalError",
    "MetricError",
]
