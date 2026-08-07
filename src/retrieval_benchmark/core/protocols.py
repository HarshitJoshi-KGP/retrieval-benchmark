"""Core protocols (interfaces) for the retrieval benchmark framework.

All major components implement these protocols so that the runner,
tracker, and analysis modules remain decoupled from concrete implementations.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from retrieval_benchmark.core.result import (
    MetricResult,
    QueryResult,
    RankedDocument,
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@runtime_checkable
class Document(Protocol):
    """Minimal document interface."""

    doc_id: str
    text: str
    metadata: dict[str, Any]


@runtime_checkable
class Query(Protocol):
    """Minimal query interface."""

    query_id: str
    text: str
    metadata: dict[str, Any]


@runtime_checkable
class Dataset(Protocol):
    """Dataset providing corpus, queries, and relevance judgments."""

    name: str

    def load(self) -> None:
        """Load corpus, queries, and qrels into memory / cache."""
        ...

    def get_corpus(self) -> list[Any]:
        """Return list of documents (or dicts with _id / title / text)."""
        ...

    def get_queries(self) -> list[Any]:
        """Return list of queries."""
        ...

    def get_qrels(self) -> dict[str, dict[str, int]]:
        """Return qrels: query_id → {doc_id → relevance}."""
        ...

    def subsample(self, corpus_size: int, seed: int = 42) -> "Dataset":
        """Return a new dataset with a subsampled corpus."""
        ...


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

@runtime_checkable
class Embedder(Protocol):
    """Produces dense vectors for documents and queries."""

    name: str
    dimension: int

    def embed_documents(self, texts: list[str], *, batch_size: int | None = None) -> Any:
        """Return (N, D) array / tensor of document embeddings."""
        ...

    def embed_queries(self, texts: list[str], *, batch_size: int | None = None) -> Any:
        """Return (N, D) array / tensor of query embeddings.
        May apply different prefixes or pooling than documents.
        """
        ...


# ---------------------------------------------------------------------------
# Indexes
# ---------------------------------------------------------------------------

@runtime_checkable
class Index(Protocol):
    """Approximate or exact nearest-neighbor index over embeddings."""

    name: str

    def build(self, embeddings: Any, doc_ids: list[str]) -> None:
        """Build the index from embeddings and corresponding doc_ids."""
        ...

    def search(self, query_embeddings: Any, top_k: int) -> list[list[RankedDocument]]:
        """Return ranked lists (one per query)."""
        ...

    def save(self, path: str) -> None:
        ...

    def load(self, path: str) -> None:
        ...

    @property
    def size_bytes(self) -> int:
        ...


# ---------------------------------------------------------------------------
# Retrievers
# ---------------------------------------------------------------------------

@runtime_checkable
class Retriever(Protocol):
    """End-to-end retrieval: index documents, then answer queries."""

    name: str

    def index(self, documents: list[Any]) -> None:
        """Build any required internal structures / indexes."""
        ...

    def search(self, queries: list[Any], top_k: int = 10) -> list[QueryResult]:
        """Return a QueryResult for each query."""
        ...


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

@runtime_checkable
class Fusion(Protocol):
    """Combine multiple ranked lists into a single ranked list."""

    name: str

    def fuse(
        self,
        ranked_lists: list[list[RankedDocument]],
        top_k: int,
    ) -> list[RankedDocument]:
        ...


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@runtime_checkable
class Metric(Protocol):
    """Computes a scalar (and optional per-query) score from results + qrels."""

    name: str

    def compute(
        self,
        query_results: list[QueryResult],
        qrels: dict[str, dict[str, int]],
    ) -> MetricResult:
        ...
