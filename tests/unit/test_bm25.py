"""Unit tests for BM25 retriever and basic IR metrics."""

from retrieval_benchmark.data.base import Document, IRDataset, Query
from retrieval_benchmark.evaluation.metrics.base import evaluate
from retrieval_benchmark.retrievers import get_retriever


def _toy_dataset() -> IRDataset:
    corpus = [
        Document(doc_id="d1", text="the cat sat on the mat"),
        Document(doc_id="d2", text="the dog chased the cat"),
        Document(doc_id="d3", text="birds fly in the sky"),
        Document(doc_id="d4", text="the cat and the dog are friends"),
        Document(doc_id="d5", text="fish swim in the ocean"),
    ]
    queries = [
        Query(query_id="q1", text="cat mat"),
        Query(query_id="q2", text="dog cat"),
        Query(query_id="q3", text="birds sky"),
    ]
    qrels = {
        "q1": {"d1": 1},
        "q2": {"d2": 1, "d4": 1},
        "q3": {"d3": 1},
    }
    return IRDataset(name="toy", corpus=corpus, queries=queries, qrels=qrels)


def test_bm25_registered():
    from retrieval_benchmark.retrievers.registry import retriever_registry
    assert "bm25" in retriever_registry


def test_bm25_index_and_search():
    ds = _toy_dataset()
    retriever = get_retriever("bm25")
    retriever.index(ds.corpus)
    results = retriever.search(ds.queries, top_k=3)

    assert len(results) == 3
    # q1 should rank d1 highly
    q1 = next(r for r in results if r.query_id == "q1")
    top_ids = [rd.doc_id for rd in q1.ranked_docs]
    assert "d1" in top_ids
    assert q1.latency_ms >= 0


def test_bm25_perfect_recall_on_toy():
    ds = _toy_dataset()
    retriever = get_retriever("bm25")
    retriever.index(ds.corpus)
    results = retriever.search(ds.queries, top_k=5)

    metrics = evaluate(results, ds.qrels, metric_names=["recall@5", "mrr"])
    by_name = {m.name: m.value for m in metrics}
    # With top_k=5 on a 5-doc corpus we should retrieve everything relevant
    assert by_name["recall@5"] == 1.0
    assert by_name["mrr"] > 0.5


def test_bm25_index_build_time():
    ds = _toy_dataset()
    retriever = get_retriever("bm25")
    retriever.index(ds.corpus)
    t = retriever.index_build_time_s()
    assert t is not None and t >= 0
