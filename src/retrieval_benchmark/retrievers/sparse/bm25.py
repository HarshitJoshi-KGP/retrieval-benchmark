"""BM25 sparse retriever.

Primary path: pure-Python BM25Okapi (always available, good for tests and
small/medium corpora).

Optional path: Pyserini / Lucene BM25 when ``backend='pyserini'`` is requested
and the ``pyserini`` package is installed.
"""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from typing import Any, Sequence

from retrieval_benchmark.core.result import RankedDocument
from retrieval_benchmark.data.base import Document, Query
from retrieval_benchmark.retrievers.base import RetrieverBase
from retrieval_benchmark.retrievers.registry import register_retriever
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------------------
# Pure-Python BM25Okapi
# ---------------------------------------------------------------------------

class BM25OkapiIndex:
    """In-memory BM25Okapi index.

    Parameters match the classic Robertson / Zaragoza formulation:
        score = IDF * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * |d|/avgdl))
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.doc_len: list[int] = []
        self.avgdl: float = 0.0
        self.N: int = 0
        # term → list of (doc_index, tf)
        self.inverted: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.idf: dict[str, float] = {}
        self._doc_text: dict[str, str] = {}

    def build(self, documents: Sequence[Document]) -> None:
        self.doc_ids = []
        self.doc_len = []
        self.inverted = defaultdict(list)
        self._doc_text = {}

        for doc in documents:
            tokens = _tokenize(doc.content())
            self.doc_ids.append(doc.doc_id)
            self.doc_len.append(len(tokens))
            self._doc_text[doc.doc_id] = doc.content()
            tf: dict[str, int] = defaultdict(int)
            for t in tokens:
                tf[t] += 1
            doc_idx = len(self.doc_ids) - 1
            for term, freq in tf.items():
                self.inverted[term].append((doc_idx, freq))

        self.N = len(self.doc_ids)
        self.avgdl = sum(self.doc_len) / self.N if self.N else 0.0

        # IDF with +0.5 smoothing (Lucene-style)
        self.idf = {}
        for term, postings in self.inverted.items():
            df = len(postings)
            self.idf[term] = math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def search(self, query_text: str, top_k: int = 10) -> list[RankedDocument]:
        if self.N == 0:
            return []
        q_tokens = _tokenize(query_text)
        scores: dict[int, float] = defaultdict(float)
        k1, b, avgdl = self.k1, self.b, self.avgdl

        for term in q_tokens:
            if term not in self.inverted:
                continue
            idf = self.idf[term]
            for doc_idx, tf in self.inverted[term]:
                dl = self.doc_len[doc_idx]
                denom = tf + k1 * (1 - b + b * dl / avgdl)
                scores[doc_idx] += idf * (tf * (k1 + 1)) / denom

        if not scores:
            return []

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results: list[RankedDocument] = []
        for rank, (doc_idx, score) in enumerate(ranked, start=1):
            did = self.doc_ids[doc_idx]
            results.append(
                RankedDocument(
                    doc_id=did,
                    rank=rank,
                    score=float(score),
                    text=self._doc_text.get(did),
                )
            )
        return results


# ---------------------------------------------------------------------------
# Retriever wrapper
# ---------------------------------------------------------------------------

class BM25Retriever(RetrieverBase):
    """BM25 retriever with pure-Python (default) or Pyserini backend."""

    def __init__(
        self,
        *,
        backend: str = "python",  # "python" | "pyserini"
        k1: float = 1.2,
        b: float = 0.75,
        **_kwargs: Any,
    ) -> None:
        self.name = "bm25"
        self.backend = backend
        self.k1 = k1
        self.b = b
        self._index: BM25OkapiIndex | None = None
        self._pyserini_searcher: Any = None
        self._index_build_time_s: float | None = None
        self._doc_ids: list[str] = []

    def index(self, documents: Sequence[Document]) -> None:
        t0 = time.perf_counter()
        if self.backend == "pyserini":
            self._index_pyserini(documents)
        else:
            self._index = BM25OkapiIndex(k1=self.k1, b=self.b)
            self._index.build(documents)
            self._doc_ids = list(self._index.doc_ids)
        self._index_build_time_s = time.perf_counter() - t0
        logger.info(
            "BM25 index built",
            backend=self.backend,
            n_docs=len(documents),
            build_time_s=round(self._index_build_time_s, 3),
        )

    def _index_pyserini(self, documents: Sequence[Document]) -> None:
        try:
            from pyserini.search.lucene import LuceneSearcher
            # Pyserini typically expects a pre-built Lucene index on disk.
            # For simplicity in this research framework we fall back to the
            # pure-Python index when a pre-built index path is not supplied.
            # A full Pyserini indexing pipeline can be added later.
            logger.warning(
                "Pyserini backend requested but online index building is not "
                "fully wired; falling back to pure-Python BM25. "
                "Provide an existing Lucene index path for true Pyserini use."
            )
            self.backend = "python"
            self._index = BM25OkapiIndex(k1=self.k1, b=self.b)
            self._index.build(documents)
            self._doc_ids = list(self._index.doc_ids)
        except ImportError:
            logger.warning("pyserini not installed; using pure-Python BM25")
            self.backend = "python"
            self._index = BM25OkapiIndex(k1=self.k1, b=self.b)
            self._index.build(documents)
            self._doc_ids = list(self._index.doc_ids)

    def _search_one(self, query: Query, top_k: int) -> list[RankedDocument]:
        if self._index is None:
            raise RuntimeError("BM25Retriever.index() must be called before search()")
        return self._index.search(query.text, top_k=top_k)


@register_retriever("bm25")
def _create_bm25(**kwargs: Any) -> BM25Retriever:
    return BM25Retriever(**kwargs)
