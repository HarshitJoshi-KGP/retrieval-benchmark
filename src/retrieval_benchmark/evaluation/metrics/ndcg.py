"""Normalized Discounted Cumulative Gain (nDCG@K)."""

from __future__ import annotations

import math

from retrieval_benchmark.core.result import MetricResult, QueryResult
from retrieval_benchmark.data.base import Qrels
from retrieval_benchmark.evaluation.metrics.base import register_metric


def _dcg(relevances: list[float]) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))


class NDCGAtK:
    """nDCG@K using graded relevance from qrels (default binary)."""

    def __init__(self, k: int = 10) -> None:
        self.k = k
        self.name = f"ndcg@{k}"

    def compute(
        self,
        query_results: list[QueryResult],
        qrels: Qrels,
    ) -> MetricResult:
        per_query: dict[str, float] = {}
        scores: list[float] = []
        for qr in query_results:
            grades = qrels.get(qr.query_id, {})
            if not grades:
                continue
            # DCG of retrieved list
            rels = [float(grades.get(rd.doc_id, 0)) for rd in qr.ranked_docs[: self.k]]
            dcg = _dcg(rels)
            # Ideal DCG
            ideal = sorted(grades.values(), reverse=True)[: self.k]
            idcg = _dcg([float(r) for r in ideal])
            ndcg = dcg / idcg if idcg > 0 else 0.0
            per_query[qr.query_id] = ndcg
            scores.append(ndcg)
        value = sum(scores) / len(scores) if scores else 0.0
        return MetricResult(name=self.name, value=value, per_query=per_query)


def _make(k: int):
    def factory(**_kwargs):
        return NDCGAtK(k=k)
    return factory


for _k in (1, 5, 10, 100):
    register_metric(f"ndcg@{_k}")(_make(_k))
