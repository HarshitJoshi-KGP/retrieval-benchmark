"""Unit tests for fusion methods and hybrid retriever."""

from retrieval_benchmark.core.result import RankedDocument
from retrieval_benchmark.data.base import Document, IRDataset, Query
from retrieval_benchmark.evaluation.metrics.base import evaluate
from retrieval_benchmark.retrievers import get_retriever
from retrieval_benchmark.retrievers.hybrid.fusion import (
    ReciprocalRankFusion,
    WeightedScoreFusion,
    LinearInterpolationFusion,
    get_fusion,
)


def _rd(doc_id: str, rank: int, score: float) -> RankedDocument:
    return RankedDocument(doc_id=doc_id, rank=rank, score=score)


def test_rrf_basic():
    list_a = [_rd("d1", 1, 10), _rd("d2", 2, 5), _rd("d3", 3, 1)]
    list_b = [_rd("d2", 1, 9), _rd("d1", 2, 4), _rd("d4", 3, 2)]
    fusion = ReciprocalRankFusion(k=60)
    fused = fusion.fuse([list_a, list_b], top_k=3)
    assert len(fused) == 3
    # d1 and d2 appear in both → should rank above d3/d4
    top_ids = {rd.doc_id for rd in fused[:2]}
    assert "d1" in top_ids and "d2" in top_ids
    assert fused[0].rank == 1


def test_weighted_fusion():
    list_a = [_rd("d1", 1, 10), _rd("d2", 2, 0)]
    list_b = [_rd("d2", 1, 10), _rd("d1", 2, 0)]
    fusion = WeightedScoreFusion(weights=[0.8, 0.2])
    fused = fusion.fuse([list_a, list_b], top_k=2)
    # Higher weight on list_a → d1 should win
    assert fused[0].doc_id == "d1"


def test_linear_interpolation():
    list_a = [_rd("d1", 1, 1.0), _rd("d2", 2, 0.0)]
    list_b = [_rd("d2", 1, 1.0), _rd("d1", 2, 0.0)]
    fusion = LinearInterpolationFusion(alpha=0.9, normalize=True)
    fused = fusion.fuse([list_a, list_b], top_k=2)
    assert fused[0].doc_id == "d1"


def test_get_fusion():
    f = get_fusion("rrf", k=30)
    assert f.name == "rrf"
    assert f.k == 30


def test_hybrid_retriever_end_to_end():
    corpus = [
        Document(doc_id="d1", text="the cat sat on the mat science research"),
        Document(doc_id="d2", text="dogs and cats are pets"),
        Document(doc_id="d3", text="quantum physics research paper"),
        Document(doc_id="d4", text="cooking recipes and food"),
    ]
    queries = [Query(query_id="q1", text="cat mat"), Query(query_id="q2", text="physics research")]
    qrels = {"q1": {"d1": 1}, "q2": {"d3": 1}}
    ds = IRDataset(name="toy-hybrid", corpus=corpus, queries=queries, qrels=qrels)

    retriever = get_retriever(
        "hybrid",
        sparse="bm25",
        dense="dense",
        fusion="rrf",
        candidate_k=4,
        dense_kwargs={"embedder": "mock-384", "index": "numpy_flat"},
    )
    retriever.index(ds.corpus)
    results = retriever.search(ds.queries, top_k=3)
    assert len(results) == 2
    assert len(results[0].ranked_docs) <= 3

    metrics = evaluate(results, qrels, metric_names=["recall@5", "mrr"])
    assert all(m.value >= 0 for m in metrics)
