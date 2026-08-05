"""FAISS IVF (Inverted File) approximate index."""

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


class FaissIVFIndex:
    """FAISS IndexIVFFlat.

    Falls back to exact NumPy search when FAISS is unavailable or the corpus
    is too small to train IVF clusters.
    """

    def __init__(
        self,
        *,
        metric: str = "ip",
        nlist: int = 100,
        nprobe: int = 10,
        **_kwargs: Any,
    ) -> None:
        self.name = "faiss_ivf"
        self.metric = metric
        self.nlist = nlist
        self.nprobe = nprobe
        self._index: Any = None
        self._doc_ids: list[str] = []
        self._dim: int = 0
        self._build_time_s: float | None = None
        self._fallback: Any = None

    def build(self, embeddings: Any, doc_ids: list[str]) -> None:
        emb = np.ascontiguousarray(np.asarray(embeddings, dtype=np.float32))
        n, dim = emb.shape

        # IVF needs enough vectors to train; fall back if too small or no FAISS
        effective_nlist = min(self.nlist, max(1, n // 10))
        if not _has_faiss() or n < effective_nlist:
            logger.warning(
                "FAISS IVF unavailable or corpus too small; using numpy_flat",
                n=n,
                nlist=effective_nlist,
            )
            from retrieval_benchmark.indexes.numpy_flat import NumpyFlatIndex
            self._fallback = NumpyFlatIndex(metric=self.metric)
            self._fallback.build(embeddings, doc_ids)
            self.name = "faiss_ivf(numpy_fallback)"
            return

        import faiss

        t0 = time.perf_counter()
        self._dim = dim
        self._doc_ids = list(doc_ids)
        quantizer = (
            faiss.IndexFlatIP(dim) if self.metric == "ip" else faiss.IndexFlatL2(dim)
        )
        metric_type = faiss.METRIC_INNER_PRODUCT if self.metric == "ip" else faiss.METRIC_L2
        self._index = faiss.IndexIVFFlat(quantizer, dim, effective_nlist, metric_type)
        self._index.train(emb)
        self._index.add(emb)
        self._index.nprobe = self.nprobe
        self._build_time_s = time.perf_counter() - t0
        logger.info(
            "FaissIVFIndex built",
            n_vectors=n,
            dim=dim,
            nlist=effective_nlist,
            nprobe=self.nprobe,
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
            ranked = [
                RankedDocument(doc_id=self._doc_ids[idx], rank=rank, score=float(score))
                for rank, (idx, score) in enumerate(zip(indices[i], scores[i]), start=1)
                if idx >= 0
            ]
            results.append(ranked)
        return results

    def save(self, path: str) -> None:
        if self._fallback is not None:
            self._fallback.save(path)
            return
        import faiss
        faiss.write_index(self._index, path)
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
        return int(self._index.ntotal * self._dim * 4)


@register_index("faiss_ivf")
def _create(**kwargs: Any) -> FaissIVFIndex:
    return FaissIVFIndex(**kwargs)
