"""FAISS IndexFlat (exact search). Falls back to NumpyFlatIndex if FAISS is unavailable."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from retrieval_benchmark.core.result import RankedDocument
from retrieval_benchmark.indexes.registry import register_index
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


def _has_faiss() -> bool:
    try:
        import faiss  # noqa: F401
        return True
    except ImportError:
        return False


class FaissFlatIndex:
    """Exact search via faiss.IndexFlatIP / IndexFlatL2."""

    def __init__(self, *, metric: str = "ip", **_kwargs: Any) -> None:
        self.name = "faiss_flat"
        self.metric = metric
        self._index: Any = None
        self._doc_ids: list[str] = []
        self._dim: int = 0
        self._build_time_s: float | None = None
        self._fallback: Any = None

    def build(self, embeddings: Any, doc_ids: list[str]) -> None:
        if not _has_faiss():
            logger.warning("FAISS not installed; falling back to numpy_flat")
            from retrieval_benchmark.indexes.numpy_flat import NumpyFlatIndex
            self._fallback = NumpyFlatIndex(metric=self.metric)
            self._fallback.build(embeddings, doc_ids)
            self.name = "faiss_flat(numpy_fallback)"
            return

        import faiss

        t0 = time.perf_counter()
        emb = np.ascontiguousarray(np.asarray(embeddings, dtype=np.float32))
        self._dim = emb.shape[1]
        self._doc_ids = list(doc_ids)

        if self.metric == "ip":
            self._index = faiss.IndexFlatIP(self._dim)
        else:
            self._index = faiss.IndexFlatL2(self._dim)

        self._index.add(emb)
        self._build_time_s = time.perf_counter() - t0
        logger.info(
            "FaissFlatIndex built",
            n_vectors=len(doc_ids),
            dim=self._dim,
            metric=self.metric,
            build_time_s=round(self._build_time_s, 4),
        )

    def search(self, query_embeddings: Any, top_k: int) -> list[list[RankedDocument]]:
        if self._fallback is not None:
            return self._fallback.search(query_embeddings, top_k)
        if self._index is None:
            raise RuntimeError("Index not built")

        q = np.ascontiguousarray(np.asarray(query_embeddings, dtype=np.float32))
        if q.ndim == 1:
            q = q.reshape(1, -1)

        k = min(top_k, len(self._doc_ids))
        scores, indices = self._index.search(q, k)

        results: list[list[RankedDocument]] = []
        for i in range(q.shape[0]):
            ranked = []
            for rank, (idx, score) in enumerate(zip(indices[i], scores[i]), start=1):
                if idx < 0:
                    continue
                ranked.append(
                    RankedDocument(
                        doc_id=self._doc_ids[idx],
                        rank=rank,
                        score=float(score),
                    )
                )
            results.append(ranked)
        return results

    def save(self, path: str) -> None:
        if self._fallback is not None:
            self._fallback.save(path)
            return
        import faiss
        faiss.write_index(self._index, path)
        # doc_ids stored alongside
        np.save(path + ".doc_ids.npy", np.array(self._doc_ids))

    def load(self, path: str) -> None:
        if not _has_faiss():
            from retrieval_benchmark.indexes.numpy_flat import NumpyFlatIndex
            self._fallback = NumpyFlatIndex(metric=self.metric)
            self._fallback.load(path)
            return
        import faiss
        self._index = faiss.read_index(path)
        self._doc_ids = list(np.load(path + ".doc_ids.npy", allow_pickle=True))
        self._dim = self._index.d

    @property
    def size_bytes(self) -> int:
        if self._fallback is not None:
            return self._fallback.size_bytes
        if self._index is None:
            return 0
        # Approximate: ntotal * d * 4 bytes
        return int(self._index.ntotal * self._dim * 4)


@register_index("faiss_flat")
def _create(**kwargs: Any) -> FaissFlatIndex:
    return FaissFlatIndex(**kwargs)
