"""Unit tests for dataset registry and synthetic loader."""

import pytest

from retrieval_benchmark.core.exceptions import ConfigurationError
from retrieval_benchmark.data import dataset_registry, get_dataset


def test_synthetic_registered():
    assert "synthetic-scifact" in dataset_registry
    assert "scifact" in dataset_registry


def test_load_synthetic():
    ds = get_dataset("synthetic-scifact", n_docs=50, n_queries=5)
    assert ds.name == "synthetic-scifact"
    assert ds.corpus_size == 50
    assert ds.num_queries == 5
    assert len(ds.qrels) == 5


def test_load_synthetic_with_subsample():
    ds = get_dataset("synthetic-scifact", n_docs=100, n_queries=10, corpus_size=30, seed=7)
    assert ds.corpus_size == 30
    assert ds.metadata.get("subsampled") is True


def test_unknown_dataset_raises():
    with pytest.raises(ConfigurationError, match="Unknown dataset"):
        get_dataset("this-does-not-exist")


def test_scifact_falls_back_to_synthetic_offline():
    """Without network / beir package data, scifact loader falls back to synthetic."""
    ds = get_dataset("scifact", corpus_size=40, seed=1)
    # Should succeed (either real data or synthetic fallback)
    assert ds.corpus_size <= 40
    assert ds.num_queries >= 1
    assert len(ds.qrels) >= 1
