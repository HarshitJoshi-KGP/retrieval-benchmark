"""Unit tests for ANN indexes."""

import numpy as np
import pytest

from retrieval_benchmark.indexes import get_index, index_registry


def _random_data(n: int = 50, d: int = 32, seed: int = 0):
    rng = np.random.RandomState(seed)
    emb = rng.randn(n, d).astype(np.float32)
    # L2 normalize for IP ≈ cosine
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    ids = [f"d{i}" for i in range(n)]
    return emb, ids


def test_indexes_registered():
    for name in ("numpy_flat", "faiss_flat", "faiss_ivf", "faiss_hnsw"):
        assert name in index_registry


def test_numpy_flat_search():
    emb, ids = _random_data()
    index = get_index("numpy_flat", metric="ip")
    index.build(emb, ids)

    # Query with the first vector → should retrieve itself at rank 1
    results = index.search(emb[0:1], top_k=5)
    assert len(results) == 1
    assert results[0][0].doc_id == "d0"
    assert results[0][0].rank == 1
    assert results[0][0].score > 0.9  # near 1.0 for self-match


def test_faiss_flat_fallback_or_native():
    emb, ids = _random_data()
    index = get_index("faiss_flat", metric="ip")
    index.build(emb, ids)
    results = index.search(emb[0:1], top_k=3)
    assert results[0][0].doc_id == "d0"


def test_faiss_ivf_small_corpus_fallback():
    emb, ids = _random_data(n=20)
    index = get_index("faiss_ivf", metric="ip", nlist=100)
    index.build(emb, ids)
    results = index.search(emb[0:1], top_k=3)
    assert results[0][0].doc_id == "d0"


def test_faiss_hnsw():
    emb, ids = _random_data()
    index = get_index("faiss_hnsw", metric="ip")
    index.build(emb, ids)
    results = index.search(emb[0:1], top_k=3)
    assert results[0][0].doc_id == "d0"


def test_index_size_bytes():
    emb, ids = _random_data(n=10, d=16)
    index = get_index("numpy_flat")
    index.build(emb, ids)
    assert index.size_bytes == 10 * 16 * 4
