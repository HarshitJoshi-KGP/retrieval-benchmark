"""Hit Rate@K (Success@K): fraction of queries with at least one relevant in top-K."""

from __future__ import annotations

from retrieval_benchmark.core.result import MetricResult, QueryResult
from retrieval_benchmark.data.base import Qrels
from retrieval_benchmark.evaluation.metrics.base import register_metric


class HitRateAtK:
    def __init__(self, k: int = 10) -> None:
        self.k = k
        self.name = f"hit_rate@{k}"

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
            retrieved = {rd.doc_id for rd in qr.ranked_docs[: self.k]}
            hit = 1.0 if relevant & retrieved else 0.0
            per_query[qr.query_id] = hit
            scores.append(hit)
        value = sum(scores) / len(scores) if scores else 0.0
        return MetricResult(name=self.name, value=value, per_query=per_query)


def _make(k: int):
    def factory(**_kwargs):
        return HitRateAtK(k=k)
    return factory


for _k in (1, 5, 10, 100):
    register_metric(f"hit_rate@{_k}")(_make(_k))
