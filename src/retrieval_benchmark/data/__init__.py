"""Data layer: dataset protocols, registry, loaders, subsampling, caching."""

from retrieval_benchmark.data.base import Document, Query, Qrels, IRDataset
from retrieval_benchmark.data.registry import dataset_registry, get_dataset
from retrieval_benchmark.data.subsample import subsample_dataset

# Side-effect import: registers all BEIR + synthetic loaders
from retrieval_benchmark.data import beir as _beir  # noqa: F401

__all__ = [
    "Document",
    "Query",
    "Qrels",
    "IRDataset",
    "dataset_registry",
    "get_dataset",
    "subsample_dataset",
]
