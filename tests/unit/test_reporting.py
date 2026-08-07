"""Unit tests for export, plots, and markdown reporting."""

from pathlib import Path

from retrieval_benchmark.core.result import (
    MetricResult,
    QueryResult,
    RankedDocument,
    RetrievalResult,
    SystemMetrics,
)
from retrieval_benchmark.reporting.export import export_metrics_csv, export_result_json
from retrieval_benchmark.reporting.markdown import generate_markdown_report
from retrieval_benchmark.reporting.plots import Plotter
from retrieval_benchmark.reporting.artifact import ArtifactStore
from retrieval_benchmark.core.result import ExperimentResult


def _make_rr(
    retriever: str,
    corpus_size: int,
    recall: float,
    latency: float,
    qps: float = 50.0,
) -> RetrievalResult:
    qr = QueryResult(
        query_id="q1",
        query_text="test",
        ranked_docs=(RankedDocument(doc_id="d1", rank=1, score=1.0),),
        latency_ms=latency,
    )
    sys_m = SystemMetrics(
        latency_mean_ms=latency,
        latency_p50_ms=latency,
        latency_p95_ms=latency * 1.5,
        latency_p99_ms=latency * 2,
        latency_std_ms=1.0,
        qps=qps,
        total_queries=1,
        total_time_s=latency / 1000,
        peak_memory_mb=100.0 + corpus_size / 100,
        index_size_mb=10.0 + corpus_size / 1000,
        index_build_time_s=0.5 + corpus_size / 10000,
        embedding_time_s=1.0,
    )
    return RetrievalResult(
        retriever_name=retriever,
        dataset_name="toy",
        corpus_size=corpus_size,
        top_k=10,
        query_results=(qr,),
        metrics=(
            MetricResult(name="recall@10", value=recall),
            MetricResult(name="mrr", value=recall * 0.9),
        ),
        system=sys_m,
    )


def test_export_csv(tmp_path: Path):
    results = [
        _make_rr("bm25", 1000, 0.8, 5.0),
        _make_rr("dense", 1000, 0.75, 12.0),
    ]
    out = export_metrics_csv(results, tmp_path / "metrics.csv")
    assert out.exists()
    text = out.read_text()
    assert "recall@10" in text
    assert "bm25" in text


def test_export_json(tmp_path: Path):
    rr = _make_rr("bm25", 1000, 0.8, 5.0)
    er = ExperimentResult(
        experiment_id="exp_test",
        config_hash="abc",
        retrieval_results=(rr,),
        seed=42,
    )
    out = export_result_json(er, tmp_path / "result.json")
    assert out.exists()
    assert "exp_test" in out.read_text()


def test_markdown_report(tmp_path: Path):
    results = [_make_rr("bm25", 1000, 0.8, 5.0)]
    out = generate_markdown_report(results, tmp_path / "report.md", title="Test Report")
    assert out.exists()
    text = out.read_text()
    assert "Test Report" in text
    assert "bm25" in text


def test_plotter_generates_files(tmp_path: Path):
    results = [
        _make_rr("bm25", 1000, 0.8, 5.0),
        _make_rr("bm25", 10000, 0.7, 8.0),
        _make_rr("dense/mock/flat", 1000, 0.75, 15.0),
        _make_rr("dense/mock/flat", 10000, 0.65, 40.0),
        _make_rr("hybrid/bm25+dense", 1000, 0.85, 18.0),
        _make_rr("hybrid/bm25+dense", 10000, 0.78, 45.0),
    ]
    plotter = Plotter(results, output_dir=tmp_path / "plots")
    paths = plotter.generate_all(k=10)
    assert len(paths) >= 4
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 0


def test_artifact_store(tmp_path: Path):
    store = ArtifactStore(root=tmp_path / "artifacts")
    d = store.path_for("benchmarks", "exp_001")
    assert d.exists()
    meta = store.write_metadata(d, experiment_id="exp_001", config_hash="xyz")
    assert meta.exists()
    assert "exp_001" in meta.read_text()
