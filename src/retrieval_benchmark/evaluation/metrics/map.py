"""Mean Average Precision (MAP)."""

from __future__ import annotations

from retrieval_benchmark.core.result import MetricResult, QueryResult
from retrieval_benchmark.data.base import Qrels
from retrieval_benchmark.evaluation.metrics.base import register_metric


class MAP:
    """Mean Average Precision.

    For each query, AP = mean of Precision@k over ranks k where a relevant
    document is retrieved. MAP is the mean of AP across queries.
    """

    def __init__(self, k: int | None = None) -> None:
        self.k = k
        self.name = "map" if k is None else f"map@{k}"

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
            hits = 0
            precision_sum = 0.0
            for rank_idx, rd in enumerate(docs, start=1):
                if rd.doc_id in relevant:
                    hits += 1
                    precision_sum += hits / rank_idx
            ap = precision_sum / len(relevant) if relevant else 0.0
            per_query[qr.query_id] = ap
            scores.append(ap)
        value = sum(scores) / len(scores) if scores else 0.0
        return MetricResult(name=self.name, value=value, per_query=per_query)


@register_metric("map")
def _map(**_kwargs) -> MAP:
    return MAP()


@register_metric("map@10")
def _map10(**_kwargs) -> MAP:
    return MAP(k=10)


@register_metric("map@100")
def _map100(**_kwargs) -> MAP:
    return MAP(k=100)
