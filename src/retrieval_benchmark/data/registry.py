"""Dataset registry.

Datasets register themselves with a unique name. Configuration files
reference datasets by that name; the runner resolves them via this registry.
"""

from __future__ import annotations

from typing import Any, Callable

from retrieval_benchmark.core.exceptions import ConfigurationError, DatasetError
from retrieval_benchmark.core.registry import Registry
from retrieval_benchmark.data.base import IRDataset
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)

# Global registry of dataset loader callables.
# A loader is a callable that accepts keyword overrides and returns an IRDataset.
DatasetLoader = Callable[..., IRDataset]

dataset_registry: Registry[DatasetLoader] = Registry("dataset")


def register_dataset(name: str) -> Callable[[DatasetLoader], DatasetLoader]:
    """Decorator to register a dataset loader under ``name``."""
    return dataset_registry.register(name)


def get_dataset(name: str, **kwargs: Any) -> IRDataset:
    """Resolve a dataset by name and load it.

    Parameters
    ----------
    name:
        Registered dataset name (e.g. ``"scifact"``, ``"fiqa"``).
    **kwargs:
        Forwarded to the loader (e.g. ``split``, ``cache_dir``, ``corpus_size``).
    """
    if not dataset_registry.contains(name):
        available = ", ".join(dataset_registry.keys()) or "(none registered)"
        raise ConfigurationError(
            f"Unknown dataset '{name}'. Available: {available}"
        )
    loader = dataset_registry.get(name)
    logger.info("Loading dataset", dataset=name, kwargs=kwargs)
    try:
        ds = loader(**kwargs)
    except Exception as exc:
        raise DatasetError(
            f"Failed to load dataset '{name}': {exc}",
            details={"name": name, "kwargs": kwargs},
        ) from exc
    logger.info("Dataset loaded", **ds.summary())
    return ds
