"""Mean Reciprocal Rank (MRR)."""

from __future__ import annotations

from retrieval_benchmark.core.result import MetricResult, QueryResult
from retrieval_benchmark.data.base import Qrels
from retrieval_benchmark.evaluation.metrics.base import register_metric


class MRR:
    """Mean over queries of 1/rank of the first relevant document."""

    def __init__(self, k: int | None = None) -> None:
        """If k is set, only consider the top-k ranks (MRR@k)."""
        self.k = k
        self.name = "mrr" if k is None else f"mrr@{k}"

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
            docs = qr.ranked_docs if self.k is None else qr.ranked_docs[: self.k]
            rr = 0.0
            for rd in docs:
                if rd.doc_id in relevant:
                    rr = 1.0 / rd.rank
                    break
            per_query[qr.query_id] = rr
            scores.append(rr)
        value = sum(scores) / len(scores) if scores else 0.0
        return MetricResult(name=self.name, value=value, per_query=per_query)


@register_metric("mrr")
def _mrr(**_kwargs) -> MRR:
    return MRR()


@register_metric("mrr@10")
def _mrr10(**_kwargs) -> MRR:
    return MRR(k=10)
