"""Unit tests for dense retriever."""

from retrieval_benchmark.data.base import Document, IRDataset, Query
from retrieval_benchmark.evaluation.metrics.base import evaluate
from retrieval_benchmark.retrievers import get_retriever


def _toy_dataset() -> IRDataset:
    # Documents with overlapping vocabulary so mock embeddings still differ
    corpus = [
        Document(doc_id="d1", text="alpha beta gamma topic science"),
        Document(doc_id="d2", text="delta epsilon zeta topic nature"),
        Document(doc_id="d3", text="alpha beta topic science research"),
        Document(doc_id="d4", text="theta iota kappa random words"),
        Document(doc_id="d5", text="lambda mu nu other content"),
    ]
    queries = [
        Query(query_id="q1", text="alpha beta science"),
        Query(query_id="q2", text="delta epsilon nature"),
    ]
    qrels = {
        "q1": {"d1": 1, "d3": 1},
        "q2": {"d2": 1},
    }
    return IRDataset(name="toy-dense", corpus=corpus, queries=queries, qrels=qrels)


def test_dense_registered():
    from retrieval_benchmark.retrievers.registry import retriever_registry
    assert "dense" in retriever_registry


def test_dense_index_and_search():
    ds = _toy_dataset()
    retriever = get_retriever(
        "dense",
        embedder="mock-384",
        index="numpy_flat",
    )
    retriever.index(ds.corpus)
    results = retriever.search(ds.queries, top_k=3)
    assert len(results) == 2
    assert results[0].latency_ms >= 0
    assert len(results[0].ranked_docs) <= 3


def test_dense_with_faiss_flat():
    ds = _toy_dataset()
    retriever = get_retriever(
        "dense",
        embedder="mock-384",
        index="faiss_flat",
    )
    retriever.index(ds.corpus)
    results = retriever.search(ds.queries, top_k=5)
    assert len(results) == 2
    # Metrics should be computable
    metrics = evaluate(results, ds.qrels, metric_names=["recall@5", "mrr"])
    assert all(m.value >= 0 for m in metrics)


def test_dense_embedding_and_build_time():
    ds = _toy_dataset()
    retriever = get_retriever("dense", embedder="mock-384", index="numpy_flat")
    retriever.index(ds.corpus)
    assert retriever.embedding_time_s is not None
    assert retriever.index_build_time_s() is not None or retriever._index_build_time_s is not None
    assert retriever.index_size_bytes > 0
