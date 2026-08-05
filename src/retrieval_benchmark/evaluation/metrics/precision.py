"""Precision@K metric."""

from __future__ import annotations

from retrieval_benchmark.core.result import MetricResult, QueryResult
from retrieval_benchmark.data.base import Qrels
from retrieval_benchmark.evaluation.metrics.base import register_metric


class PrecisionAtK:
    """Fraction of the top-K retrieved documents that are relevant."""

    def __init__(self, k: int = 10) -> None:
        self.k = k
        self.name = f"precision@{k}"

    def compute(
        self,
        query_results: list[QueryResult],
        qrels: Qrels,
    ) -> MetricResult:
        per_query: dict[str, float] = {}
        scores: list[float] = []
        for qr in query_results:
            relevant = set(qrels.get(qr.query_id, {}).keys())
            if not relevant:
                continue
            retrieved = [rd.doc_id for rd in qr.ranked_docs[: self.k]]
            if not retrieved:
                score = 0.0
            else:
                hits = sum(1 for did in retrieved if did in relevant)
                score = hits / len(retrieved)
            per_query[qr.query_id] = score
            scores.append(score)
        value = sum(scores) / len(scores) if scores else 0.0
        return MetricResult(name=self.name, value=value, per_query=per_query)


def _make(k: int):
    def factory(**_kwargs):
        return PrecisionAtK(k=k)
    return factory


for _k in (1, 5, 10, 100):
    register_metric(f"precision@{_k}")(_make(_k))
