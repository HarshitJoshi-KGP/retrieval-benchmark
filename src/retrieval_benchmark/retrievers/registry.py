"""Retriever registry."""

from __future__ import annotations

from typing import Any, Callable

from retrieval_benchmark.core.exceptions import ConfigurationError, RetrievalError
from retrieval_benchmark.core.registry import Registry
from retrieval_benchmark.core.protocols import Retriever
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)

RetrieverFactory = Callable[..., Retriever]
retriever_registry: Registry[RetrieverFactory] = Registry("retriever")


def register_retriever(name: str) -> Callable[[RetrieverFactory], RetrieverFactory]:
    return retriever_registry.register(name)


def get_retriever(name: str, **kwargs: Any) -> Retriever:
    if not retriever_registry.contains(name):
        available = ", ".join(retriever_registry.keys()) or "(none)"
        raise ConfigurationError(f"Unknown retriever '{name}'. Available: {available}")
    factory = retriever_registry.get(name)
    logger.info("Creating retriever", retriever=name, kwargs={k: v for k, v in kwargs.items() if k != "documents"})
    try:
        return factory(**kwargs)
    except Exception as exc:
        raise RetrievalError(
            f"Failed to create retriever '{name}': {exc}",
            details={"name": name},
        ) from exc
