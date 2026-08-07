"""Shared utilities for retriever implementations."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Sequence

from retrieval_benchmark.core.result import QueryResult, RankedDocument
from retrieval_benchmark.data.base import Document, Query
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


class RetrieverBase(ABC):
    """Abstract base that implements the Retriever protocol with timing helpers."""

    name: str

    @abstractmethod
    def index(self, documents: Sequence[Document]) -> None:
        """Build internal index structures from documents."""
        ...

    @abstractmethod
    def _search_one(self, query: Query, top_k: int) -> list[RankedDocument]:
        """Return ranked documents for a single query (implementation-specific)."""
        ...

    def search(
        self,
        queries: Sequence[Query],
        top_k: int = 10,
    ) -> list[QueryResult]:
        """Search all queries and record per-query latency."""
        results: list[QueryResult] = []
        for q in queries:
            t0 = time.perf_counter()
            ranked = self._search_one(q, top_k)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            results.append(
                QueryResult(
                    query_id=q.query_id,
                    query_text=q.text,
                    ranked_docs=tuple(ranked),
                    latency_ms=latency_ms,
                )
            )
        return results

    def index_build_time_s(self) -> float | None:
        """Optional: seconds spent building the index (set by subclasses)."""
        return getattr(self, "_index_build_time_s", None)
