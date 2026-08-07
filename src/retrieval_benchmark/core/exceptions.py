"""Domain-specific exceptions for the retrieval benchmark framework."""

from __future__ import annotations


class RetrievalBenchmarkError(Exception):
    """Base exception for all retrieval-benchmark errors."""

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(RetrievalBenchmarkError):
    """Invalid or missing configuration."""


class DatasetError(RetrievalBenchmarkError):
    """Dataset loading, validation, or subsampling failure."""


class EmbeddingError(RetrievalBenchmarkError):
    """Embedding generation or cache failure."""


class IndexError(RetrievalBenchmarkError):
    """Index build or search failure.

    Note: This shadows the builtin IndexError intentionally for domain clarity.
    Import as `from retrieval_benchmark.core.exceptions import IndexError`.
    """


class RetrievalError(RetrievalBenchmarkError):
    """Retriever execution failure."""


class MetricError(RetrievalBenchmarkError):
    """Metric computation failure."""


class ExperimentError(RetrievalBenchmarkError):
    """Experiment tracking, sweeping, or execution failure."""


class ArtifactError(RetrievalBenchmarkError):
    """Artifact storage, loading, or versioning failure."""
