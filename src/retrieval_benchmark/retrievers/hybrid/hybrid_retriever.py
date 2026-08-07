"""Hybrid retriever: runs sparse + dense, then fuses ranked lists."""

from __future__ import annotations

import time
from typing import Any, Sequence

from retrieval_benchmark.core.protocols import Retriever
from retrieval_benchmark.core.result import QueryResult, RankedDocument
from retrieval_benchmark.data.base import Document, Query
from retrieval_benchmark.retrievers.base import RetrieverBase
from retrieval_benchmark.retrievers.hybrid.fusion import get_fusion
from retrieval_benchmark.retrievers.registry import get_retriever, register_retriever
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


class HybridRetriever(RetrieverBase):
    """Combine a sparse and a dense retriever via a fusion method.

    Parameters
    ----------
    sparse:
        Retriever name or instance (default ``"bm25"``).
    dense:
        Retriever name or instance (default ``"dense"``).
    fusion:
        Fusion method name: ``"rrf"`` | ``"weighted"`` | ``"linear"``.
    fusion_kwargs:
        Arguments for the fusion method (e.g. ``k`` for RRF, ``alpha`` for linear).
    candidate_k:
        Number of candidates to retrieve from each component before fusion.
        Should be >= final top_k.
    sparse_kwargs / dense_kwargs:
        Forwarded when constructing component retrievers from names.
    """

    def __init__(
        self,
        *,
        sparse: str | Retriever = "bm25",
        dense: str | Retriever = "dense",
        fusion: str = "rrf",
        fusion_kwargs: dict[str, Any] | None = None,
        candidate_k: int = 100,
        sparse_kwargs: dict[str, Any] | None = None,
        dense_kwargs: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> None:
        self.candidate_k = candidate_k
        self.fusion = get_fusion(fusion, **(fusion_kwargs or {}))

        if isinstance(sparse, str):
            self.sparse: Retriever = get_retriever(sparse, **(sparse_kwargs or {}))
        else:
            self.sparse = sparse

        if isinstance(dense, str):
            # Default dense to mock embedder + numpy for offline safety
            dk = {"embedder": "mock-384", "index": "numpy_flat"}
            dk.update(dense_kwargs or {})
            self.dense: Retriever = get_retriever(dense, **dk)
        else:
            self.dense = dense

        sparse_name = getattr(self.sparse, "name", "sparse")
        dense_name = getattr(self.dense, "name", "dense")
        self.name = f"hybrid/{sparse_name}+{dense_name}/{self.fusion.name}"
        self._index_build_time_s: float | None = None
        self._indexed = False

    def index(self, documents: Sequence[Document]) -> None:
        t0 = time.perf_counter()
        self.sparse.index(documents)
        self.dense.index(documents)
        self._index_build_time_s = time.perf_counter() - t0
        self._indexed = True
        logger.info(
            "Hybrid index built",
            retriever=self.name,
            build_time_s=round(self._index_build_time_s, 3),
        )

    def _search_one(self, query: Query, top_k: int) -> list[RankedDocument]:
        # Not used — we override search() for batch efficiency
        raise NotImplementedError

    def search(
        self,
        queries: Sequence[Query],
        top_k: int = 10,
    ) -> list[QueryResult]:
        if not self._indexed:
            raise RuntimeError("HybridRetriever.index() must be called before search()")

        k = max(top_k, self.candidate_k)

        t0 = time.perf_counter()
        sparse_results = self.sparse.search(queries, top_k=k)
        sparse_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        dense_results = self.dense.search(queries, top_k=k)
        dense_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        results: list[QueryResult] = []
        for sq, dq, q in zip(sparse_results, dense_results, queries):
            fused = self.fusion.fuse(
                [list(sq.ranked_docs), list(dq.ranked_docs)],
                top_k=top_k,
            )
            results.append(
                QueryResult(
                    query_id=q.query_id,
                    query_text=q.text,
                    ranked_docs=tuple(fused),
                    latency_ms=(sparse_ms + dense_ms) / max(len(queries), 1),
                    metadata={
                        "sparse_batch_ms": sparse_ms,
                        "dense_batch_ms": dense_ms,
                        "fusion": self.fusion.name,
                    },
                )
            )
        fusion_ms = (time.perf_counter() - t2) * 1000.0
        logger.debug(
            "Hybrid search done",
            n_queries=len(queries),
            sparse_ms=round(sparse_ms, 2),
            dense_ms=round(dense_ms, 2),
            fusion_ms=round(fusion_ms, 2),
        )
        return results


@register_retriever("hybrid")
def _create_hybrid(**kwargs: Any) -> HybridRetriever:
    return HybridRetriever(**kwargs)
