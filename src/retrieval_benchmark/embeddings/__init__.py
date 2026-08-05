"""Embedding generation layer: model registry, SentenceTransformers backend, cache."""

from retrieval_benchmark.embeddings.registry import (
    embedder_registry,
    get_embedder,
    ModelSpec,
)
from retrieval_benchmark.embeddings.cache import EmbeddingCache

# Side-effect: register built-in models
from retrieval_benchmark.embeddings import sentence_transformer as _st  # noqa: F401
from retrieval_benchmark.embeddings import mock as _mock  # noqa: F401

__all__ = [
    "embedder_registry",
    "get_embedder",
    "ModelSpec",
    "EmbeddingCache",
]
