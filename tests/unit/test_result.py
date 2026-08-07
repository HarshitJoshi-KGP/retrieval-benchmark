"""Unit tests for the hierarchical result model."""

from retrieval_benchmark.core.result import (
    ExperimentResult,
    MetricResult,
    QueryResult,
    RankedDocument,
    RetrievalResult,
    SystemMetrics,
)


def _make_query_result(qid: str = "q1") -> QueryResult:
    docs = (
        RankedDocument(doc_id="d1", rank=1, score=0.9),
        RankedDocument(doc_id="d2", rank=2, score=0.7),
    )
    return QueryResult(
        query_id=qid,
        query_text="test query",
        ranked_docs=docs,
        latency_ms=12.5,
    )


def test_ranked_document_immutable():
    rd = RankedDocument(doc_id="d1", rank=1, score=0.5)
    assert rd.doc_id == "d1"
    d = rd.to_dict()
    assert d["score"] == 0.5


def test_query_result():
    qr = _make_query_result()
    assert qr.top_k == 2
    assert len(qr.to_dict()["ranked_docs"]) == 2


def test_experiment_result_summary():
    sys_m = SystemMetrics(
        latency_mean_ms=10.0,
        latency_p50_ms=9.0,
        latency_p95_ms=20.0,
        latency_p99_ms=30.0,
        latency_std_ms=3.0,
        qps=100.0,
        total_queries=50,
        total_time_s=0.5,
        peak_memory_mb=512.0,
    )
    metrics = (
        MetricResult(name="recall@10", value=0.85),
        MetricResult(name="mrr", value=0.72),
    )
    rr = RetrievalResult(
        retriever_name="bm25",
        dataset_name="scifact",
        corpus_size=1000,
        top_k=10,
        query_results=(_make_query_result(),),
        metrics=metrics,
        system=sys_m,
    )
    er = ExperimentResult(
        experiment_id="exp_test",
        config_hash="abc123",
        retrieval_results=(rr,),
        seed=42,
    )
    summary = er.summary_metrics()
    assert any(r["metric"] == "recall@10" and r["value"] == 0.85 for r in summary)
    assert er.to_dict()["experiment_id"] == "exp_test"
