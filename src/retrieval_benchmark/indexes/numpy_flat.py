"""Exact brute-force index using NumPy (always available, no FAISS required)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from retrieval_benchmark.core.result import RankedDocument
from retrieval_benchmark.indexes.registry import register_index
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


class NumpyFlatIndex:
    """Exact L2 / inner-product search via NumPy.

    When embeddings are L2-normalized, inner-product ≡ cosine similarity.
    """

    def __init__(self, *, metric: str = "ip", **_kwargs: Any) -> None:
        """
        metric: "ip" (inner product, default) or "l2"
        """
        self.name = "numpy_flat"
        self.metric = metric
        self._embeddings: np.ndarray | None = None
        self._doc_ids: list[str] = []
        self._build_time_s: float | None = None

    def build(self, embeddings: Any, doc_ids: list[str]) -> None:
        t0 = time.perf_counter()
        self._embeddings = np.asarray(embeddings, dtype=np.float32)
        if self._embeddings.ndim != 2:
            raise ValueError(f"Expected 2-D embeddings, got shape {self._embeddings.shape}")
        if len(doc_ids) != self._embeddings.shape[0]:
            raise ValueError("doc_ids length must match number of embeddings")
        self._doc_ids = list(doc_ids)
        self._build_time_s = time.perf_counter() - t0
        logger.info(
            "NumpyFlatIndex built",
            n_vectors=len(doc_ids),
            dim=self._embeddings.shape[1],
            metric=self.metric,
            build_time_s=round(self._build_time_s, 4),
        )

    def search(self, query_embeddings: Any, top_k: int) -> list[list[RankedDocument]]:
        if self._embeddings is None:
            raise RuntimeError("Index not built")
        q = np.asarray(query_embeddings, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)

        if self.metric == "ip":
            scores = q @ self._embeddings.T  # (nq, n)
        else:
            # L2 distance → convert to similarity (negative distance)
            # ||q - d||^2 = ||q||^2 + ||d||^2 - 2 q·d
            scores = -(
                np.sum(q**2, axis=1, keepdims=True)
                + np.sum(self._embeddings**2, axis=1)
                - 2 * (q @ self._embeddings.T)
            )

        nq = q.shape[0]
        k = min(top_k, self._embeddings.shape[0])
        results: list[list[RankedDocument]] = []
        for i in range(nq):
            # argpartition for efficiency, then sort the top-k
            idx = np.argpartition(-scores[i], kth=k - 1)[:k]
            idx = idx[np.argsort(-scores[i, idx])]
            ranked = [
                RankedDocument(
                    doc_id=self._doc_ids[j],
                    rank=rank,
                    score=float(scores[i, j]),
                )
                for rank, j in enumerate(idx, start=1)
            ]
            results.append(ranked)
        return results

    def save(self, path: str) -> None:
        if self._embeddings is None:
            raise RuntimeError("Nothing to save")
        np.savez_compressed(
            path,
            embeddings=self._embeddings,
            doc_ids=np.array(self._doc_ids),
            metric=np.array([self.metric]),
        )

    def load(self, path: str) -> None:
        data = np.load(path, allow_pickle=True)
        self._embeddings = data["embeddings"]
        self._doc_ids = list(data["doc_ids"])
        self.metric = str(data["metric"][0])

    @property
    def size_bytes(self) -> int:
        if self._embeddings is None:
            return 0
        return int(self._embeddings.nbytes)


@register_index("numpy_flat")
def _create_numpy_flat(**kwargs: Any) -> NumpyFlatIndex:
    return NumpyFlatIndex(**kwargs)
