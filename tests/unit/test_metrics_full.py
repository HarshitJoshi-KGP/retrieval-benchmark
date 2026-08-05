"""Unit tests for the full IR metric suite and system metrics."""

from retrieval_benchmark.core.result import QueryResult, RankedDocument
from retrieval_benchmark.evaluation import evaluate, metric_registry, compute_system_metrics


def _qr(qid: str, doc_ids: list[str], latency: float = 5.0) -> QueryResult:
    ranked = tuple(
        RankedDocument(doc_id=did, rank=i + 1, score=1.0 / (i + 1))
        for i, did in enumerate(doc_ids)
    )
    return QueryResult(query_id=qid, query_text="q", ranked_docs=ranked, latency_ms=latency)


def test_all_expected_metrics_registered():
    expected = [
        "recall@1", "recall@5", "recall@10", "recall@100",
        "precision@1", "precision@5", "precision@10", "precision@100",
        "mrr", "mrr@10",
        "map", "map@10", "map@100",
        "ndcg@1", "ndcg@5", "ndcg@10", "ndcg@100",
        "hit_rate@1", "hit_rate@5", "hit_rate@10", "hit_rate@100",
    ]
    for name in expected:
        assert name in metric_registry, f"Missing metric: {name}"


def test_metrics_on_perfect_ranking():
    results = [
        _qr("q1", ["d1", "d2", "d3"]),
        _qr("q2", ["d4", "d5", "d6"]),
    ]
    qrels = {
        "q1": {"d1": 1},
        "q2": {"d4": 1},
    }
    metrics = evaluate(
        results,
        qrels,
        metric_names=["recall@1", "recall@10", "precision@1", "mrr", "map", "ndcg@10", "hit_rate@1"],
    )
    by_name = {m.name: m.value for m in metrics}
    assert by_name["recall@1"] == 1.0
    assert by_name["mrr"] == 1.0
    assert by_name["hit_rate@1"] == 1.0
    assert by_name["ndcg@10"] == 1.0
    assert by_name["map"] == 1.0


def test_metrics_on_imperfect_ranking():
    results = [
        _qr("q1", ["d9", "d1", "d2"]),  # relevant at rank 2
    ]
    qrels = {"q1": {"d1": 1}}
    metrics = evaluate(results, qrels, metric_names=["mrr", "recall@1", "recall@5", "hit_rate@1", "hit_rate@5"])
    by_name = {m.name: m.value for m in metrics}
    assert abs(by_name["mrr"] - 0.5) < 1e-9
    assert by_name["recall@1"] == 0.0
    assert by_name["recall@5"] == 1.0
    assert by_name["hit_rate@1"] == 0.0
    assert by_name["hit_rate@5"] == 1.0


def test_system_metrics():
    results = [
        _qr("q1", ["d1"], latency=10.0),
        _qr("q2", ["d2"], latency=20.0),
        _qr("q3", ["d3"], latency=30.0),
        _qr("q4", ["d4"], latency=40.0),
    ]
    sys_m = compute_system_metrics(results, total_time_s=0.1, index_size_mb=12.5)
    assert sys_m.total_queries == 4
    assert abs(sys_m.latency_mean_ms - 25.0) < 1e-6
    assert 20.0 <= sys_m.latency_p50_ms <= 30.0
    assert sys_m.qps == 40.0  # 4 / 0.1
    assert sys_m.index_size_mb == 12.5
