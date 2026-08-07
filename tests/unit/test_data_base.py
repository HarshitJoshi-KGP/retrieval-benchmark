"""Unit tests for data models."""

from retrieval_benchmark.data.base import Document, IRDataset, Query


def test_document_content_with_title():
    d = Document(doc_id="1", text="body", title="Title")
    assert d.content() == "Title body"


def test_document_content_without_title():
    d = Document(doc_id="1", text="body only")
    assert d.content() == "body only"


def test_ir_dataset_summary():
    corpus = [Document(doc_id="d1", text="a"), Document(doc_id="d2", text="b")]
    queries = [Query(query_id="q1", text="q")]
    qrels = {"q1": {"d1": 1}}
    ds = IRDataset(name="test", corpus=corpus, queries=queries, qrels=qrels)
    s = ds.summary()
    assert s["corpus_size"] == 2
    assert s["num_queries"] == 1
    assert s["num_qrel_entries"] == 1
    assert ds.get_document("d1") is not None
    assert ds.get_query("q1") is not None
    assert ds.relevant_docs("q1") == {"d1": 1}
