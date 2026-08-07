"""Dense retriever: Embedder → Index → ranked results."""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from retrieval_benchmark.core.protocols import Embedder, Index
from retrieval_benchmark.core.result import QueryResult, RankedDocument
from retrieval_benchmark.data.base import Document, Query
from retrieval_benchmark.embeddings import get_embedder
from retrieval_benchmark.indexes import get_index
from retrieval_benchmark.retrievers.base import RetrieverBase
from retrieval_benchmark.retrievers.registry import register_retriever
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


class DenseRetriever(RetrieverBase):
    """Dense retrieval pipeline.

    Parameters
    ----------
    embedder:
        Registered embedder name (e.g. ``"mock-384"``, ``"bge-small"``)
        or an already-constructed Embedder instance.
    index:
        Registered index name (e.g. ``"numpy_flat"``, ``"faiss_flat"``)
        or an already-constructed Index instance.
    embedder_kwargs / index_kwargs:
        Forwarded when constructing from registry names.
    """

    def __init__(
        self,
        *,
        embedder: str | Embedder = "mock-384",
        index: str | Index = "numpy_flat",
        embedder_kwargs: dict[str, Any] | None = None,
        index_kwargs: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> None:
        self.name = "dense"
        self._embedder_kwargs = embedder_kwargs or {}
        self._index_kwargs = index_kwargs or {}

        if isinstance(embedder, str):
            self.embedder: Embedder = get_embedder(embedder, **self._embedder_kwargs)
            self._embedder_name = embedder
        else:
            self.embedder = embedder
            self._embedder_name = getattr(embedder, "name", "custom")

        if isinstance(index, str):
            self.index_backend: Index = get_index(index, **self._index_kwargs)
            self._index_name = index
        else:
            self.index_backend = index
            self._index_name = getattr(index, "name", "custom")

        self.name = f"dense/{self._embedder_name}/{self._index_name}"
        self._doc_ids: list[str] = []
        self._index_build_time_s: float | None = None
        self._embedding_time_s: float | None = None
        self._indexed = False

    def index(self, documents: Sequence[Document]) -> None:
        texts = [d.content() for d in documents]
        self._doc_ids = [d.doc_id for d in documents]

        t0 = time.perf_counter()
        embeddings = self.embedder.embed_documents(texts)
        self._embedding_time_s = time.perf_counter() - t0

        embeddings = np.asarray(embeddings, dtype=np.float32)
        logger.info(
            "Documents embedded",
            n=len(documents),
            dim=embeddings.shape[1] if embeddings.ndim == 2 else None,
            embedding_time_s=round(self._embedding_time_s, 3),
        )

        t1 = time.perf_counter()
        self.index_backend.build(embeddings, self._doc_ids)
        self._index_build_time_s = time.perf_counter() - t1
        self._indexed = True
        logger.info(
            "Dense index ready",
            retriever=self.name,
            index_build_time_s=round(self._index_build_time_s, 3),
        )

    def _search_one(self, query: Query, top_k: int) -> list[RankedDocument]:
        """Single-query path required to satisfy ``RetrieverBase``'s abstract
        method. Not used internally: :meth:`search` below overrides the base
        implementation to batch-embed all queries at once instead, which is
        why this method is never called in this class's own code path.
        """
        q_emb = self.embedder.embed_queries([query.text])
        ranked_lists = self.index_backend.search(q_emb, top_k)
        return ranked_lists[0] if ranked_lists else []

    def search(self, queries: Sequence[Query], top_k: int = 10) -> list[QueryResult]:
        """Batch-embed all queries at once, then run a single batched index search.

        This is the sole search path for :class:`DenseRetriever` — queries are
        never embedded or searched one at a time, since batching is
        substantially faster for both the embedder and most ANN indexes.

        Note on ``latency_ms``: batch embedding + batch index search time is
        split evenly across the queries in the batch. This is a reporting
        approximation, not a true per-query measurement — see the
        ``embed_batch_ms`` / ``search_batch_ms`` metadata for the real batch
        totals.
        """
        if not self._indexed:
            raise RuntimeError("DenseRetriever.index() must be called before search()")

        texts = [q.text for q in queries]
        t0 = time.perf_counter()
        q_embs = self.embedder.embed_queries(texts)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        all_ranked = self.index_backend.search(q_embs, top_k)
        search_ms = (time.perf_counter() - t1) * 1000.0

        n = len(queries)
        # Distribute time evenly for reporting (approximation) -- see docstring.
        per_query_ms = (embed_ms + search_ms) / max(n, 1)

        results: list[QueryResult] = []
        for q, ranked in zip(queries, all_ranked):
            results.append(
                QueryResult(
                    query_id=q.query_id,
                    query_text=q.text,
                    ranked_docs=tuple(ranked),
                    latency_ms=per_query_ms,
                    metadata={
                        "embed_batch_ms": embed_ms,
                        "search_batch_ms": search_ms,
                    },
                )
            )
        return results

    @property
    def embedding_time_s(self) -> float | None:
        return self._embedding_time_s

    @property
    def index_size_bytes(self) -> int:
        return getattr(self.index_backend, "size_bytes", 0)


@register_retriever("dense")
def _create_dense(**kwargs: Any) -> DenseRetriever:
    return DenseRetriever(**kwargs)
