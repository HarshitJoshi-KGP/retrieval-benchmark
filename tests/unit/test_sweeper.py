"""Unit tests for parameter sweep expansion."""

from retrieval_benchmark.experiments.sweeper import describe_sweep, expand_sweep


def test_no_sweep():
    cfg = {"retriever": "bm25", "top_k": 10}
    runs = expand_sweep(cfg)
    assert len(runs) == 1
    assert runs[0]["retriever"] == "bm25"


def test_single_axis():
    cfg = {"retriever": ["bm25", "dense"], "top_k": 10}
    runs = expand_sweep(cfg)
    assert len(runs) == 2
    assert {r["retriever"] for r in runs} == {"bm25", "dense"}
    assert all(r["top_k"] == 10 for r in runs)


def test_cartesian():
    cfg = {
        "retriever": ["bm25", "dense"],
        "top_k": [10, 100],
        "corpus_size": [1000, 10000],
    }
    runs = expand_sweep(cfg)
    assert len(runs) == 8  # 2 * 2 * 2
    # All values should be scalars now
    for r in runs:
        assert isinstance(r["retriever"], str)
        assert isinstance(r["top_k"], int)
        assert isinstance(r["corpus_size"], int)


def test_nested_axis():
    cfg = {
        "embedder": {"name": ["bge-small", "e5-base"], "batch_size": 32},
        "top_k": 10,
    }
    runs = expand_sweep(cfg)
    assert len(runs) == 2
    names = {r["embedder"]["name"] for r in runs}
    assert names == {"bge-small", "e5-base"}
    assert all(r["embedder"]["batch_size"] == 32 for r in runs)


def test_describe_sweep():
    cfg = {"a": [1, 2, 3], "b": ["x", "y"]}
    info = describe_sweep(cfg)
    assert info["n_axes"] == 2
    assert info["n_runs"] == 6
    assert info["axes"]["a"] == [1, 2, 3]
