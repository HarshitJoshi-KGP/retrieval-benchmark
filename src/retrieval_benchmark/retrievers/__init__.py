"""Retrievers: sparse, dense, and hybrid."""

from retrieval_benchmark.retrievers.base import RetrieverBase
from retrieval_benchmark.retrievers.registry import (
    retriever_registry,
    get_retriever,
)

# Side-effect imports register concrete retrievers
from retrieval_benchmark.retrievers.sparse import bm25 as _bm25  # noqa: F401
from retrieval_benchmark.retrievers.dense import dense_retriever as _dense  # noqa: F401
from retrieval_benchmark.retrievers.hybrid import hybrid_retriever as _hybrid  # noqa: F401

__all__ = [
    "RetrieverBase",
    "retriever_registry",
    "get_retriever",
]
