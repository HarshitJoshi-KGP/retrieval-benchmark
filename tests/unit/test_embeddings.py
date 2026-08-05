"""Unit tests for embedding registry, mock embedder, and cache."""

import numpy as np
import pytest

from retrieval_benchmark.core.exceptions import ConfigurationError
from retrieval_benchmark.embeddings import (
    EmbeddingCache,
    embedder_registry,
    get_embedder,
)
from retrieval_benchmark.embeddings.registry import get_model_spec


def test_models_registered():
    assert "mock-384" in embedder_registry
    assert "mock-768" in embedder_registry
    assert "bge-small-en-v1.5" in embedder_registry
    assert "e5-base-v2" in embedder_registry
    assert "all-MiniLM-L6-v2" in embedder_registry


def test_get_model_spec():
    spec = get_model_spec("e5-base-v2")
    assert spec.dimension == 768
    assert spec.query_prefix == "query: "
    assert spec.document_prefix == "passage: "
    assert spec.apply_query_prefix("hello") == "query: hello"


def test_unknown_model_raises():
    with pytest.raises(ConfigurationError):
        get_embedder("this-model-does-not-exist")


def test_mock_embedder_shape_and_norm():
    emb = get_embedder("mock-384")
    docs = ["hello world", "another document"]
    vectors = emb.embed_documents(docs)
    assert vectors.shape == (2, 384)
    norms = np.linalg.norm(vectors, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_mock_embedder_deterministic():
    emb = get_embedder("mock-384")
    a = emb.embed_queries(["test query"])
    b = emb.embed_queries(["test query"])
    np.testing.assert_array_equal(a, b)


def test_mock_query_prefix_changes_vector():
    emb = get_embedder("mock-768")  # has query/document prefixes
    q = emb.embed_queries(["same text"])
    d = emb.embed_documents(["same text"])
    # Prefixes differ → vectors must differ
    assert not np.allclose(q, d)


def test_embedding_cache(tmp_path):
    cache = EmbeddingCache(model_name="test-model", dimension=8, cache_dir=tmp_path)
    vec = np.arange(8, dtype=np.float32)
    assert cache.get("hello") is None
    cache.put("hello", vec)
    got = cache.get("hello")
    assert got is not None
    np.testing.assert_array_equal(got, vec)

    # Disk persistence: new cache instance should load from disk
    cache2 = EmbeddingCache(model_name="test-model", dimension=8, cache_dir=tmp_path)
    got2 = cache2.get("hello")
    assert got2 is not None
    np.testing.assert_array_equal(got2, vec)


def test_cache_batch(tmp_path):
    cache = EmbeddingCache(model_name="m", dimension=4, cache_dir=tmp_path)
    texts = ["a", "b", "c"]
    results, missing = cache.get_batch(texts)
    assert missing == [0, 1, 2]
    embs = np.eye(3, 4, dtype=np.float32)
    cache.put_batch(texts, embs)
    results2, missing2 = cache.get_batch(texts)
    assert missing2 == []
    assert results2[0] is not None
