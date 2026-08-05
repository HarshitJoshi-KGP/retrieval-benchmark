"""Unit tests for corpus subsampling."""

from retrieval_benchmark.data.base import Document, IRDataset, Query
from retrieval_benchmark.data.subsample import subsample_dataset


def _make_dataset(n_docs: int = 100, n_queries: int = 10) -> IRDataset:
    corpus = [Document(doc_id=f"d{i}", text=f"doc {i}") for i in range(n_docs)]
    queries = [Query(query_id=f"q{i}", text=f"query {i}") for i in range(n_queries)]
    # Each query relevant to docs i, i+1, i+2
    qrels = {
        f"q{i}": {f"d{i}": 1, f"d{(i+1) % n_docs}": 1, f"d{(i+2) % n_docs}": 1}
        for i in range(n_queries)
    }
    return IRDataset(name="toy", corpus=corpus, queries=queries, qrels=qrels)


def test_no_subsample_when_large_enough():
    ds = _make_dataset(50)
    out = subsample_dataset(ds, corpus_size=100, seed=42)
    assert out.corpus_size == 50
    assert out.metadata["subsampled"] is False


def test_subsample_reduces_size():
    ds = _make_dataset(100)
    out = subsample_dataset(ds, corpus_size=30, seed=42)
    assert out.corpus_size == 30
    assert out.metadata["subsampled"] is True
    assert out.metadata["original_corpus_size"] == 100


def test_subsample_keeps_relevant_docs():
    ds = _make_dataset(100, n_queries=5)
    out = subsample_dataset(ds, corpus_size=40, seed=0)
    # Every kept query must still have at least one relevant doc
    for q in out.queries:
        rels = out.relevant_docs(q.query_id)
        assert len(rels) >= 1
        for did in rels:
            assert out.get_document(did) is not None


def test_subsample_reproducible():
    ds = _make_dataset(80)
    a = subsample_dataset(ds, corpus_size=25, seed=123)
    b = subsample_dataset(ds, corpus_size=25, seed=123)
    assert [d.doc_id for d in a.corpus] == [d.doc_id for d in b.corpus]
