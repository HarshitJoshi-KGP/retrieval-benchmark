"""Index registry.

Nearest-neighbor index backends (FAISS Flat/IVF/HNSW, NumPy-exact) register
themselves here under a short name. Retrievers and configs resolve a backend
by name via `get_index`/`index_registry`, so a new index implementation only
needs to register itself -- no other module needs to change.
"""

from __future__ import annotations

from typing import Any, Callable

from retrieval_benchmark.core.exceptions import ConfigurationError, IndexError as RBIndexError
from retrieval_benchmark.core.registry import Registry
from retrieval_benchmark.core.protocols import Index
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)

IndexFactory = Callable[..., Index]
index_registry: Registry[IndexFactory] = Registry("index")


def register_index(name: str) -> Callable[[IndexFactory], IndexFactory]:
    return index_registry.register(name)


def get_index(name: str, **kwargs: Any) -> Index:
    if not index_registry.contains(name):
        available = ", ".join(index_registry.keys()) or "(none)"
        raise ConfigurationError(f"Unknown index '{name}'. Available: {available}")
    factory = index_registry.get(name)
    logger.info("Creating index", index=name)
    try:
        return factory(**kwargs)
    except Exception as exc:
        raise RBIndexError(
            f"Failed to create index '{name}': {exc}",
            details={"name": name},
        ) from exc
