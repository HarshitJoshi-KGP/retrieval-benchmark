"""Embedding model registry and metadata specifications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from retrieval_benchmark.core.exceptions import ConfigurationError, EmbeddingError
from retrieval_benchmark.core.registry import Registry
from retrieval_benchmark.core.protocols import Embedder
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Metadata describing an embedding model.

    Stored in the registry so that callers (and configs) can reason about
    dimension, normalization, prefixes, and recommended batch size without
    instantiating the model.
    """

    name: str
    model_name_or_path: str
    dimension: int
    normalize: bool = True
    batch_size: int = 64
    max_length: int = 512
    pooling: str = "mean"  # mean | cls | last
    query_prefix: str = ""
    document_prefix: str = ""
    # Extra kwargs forwarded to the backend constructor
    backend_kwargs: dict[str, Any] = field(default_factory=dict)

    def apply_query_prefix(self, text: str) -> str:
        if self.query_prefix:
            return f"{self.query_prefix}{text}"
        return text

    def apply_document_prefix(self, text: str) -> str:
        if self.document_prefix:
            return f"{self.document_prefix}{text}"
        return text


# Registry of ModelSpec (metadata) and a separate factory registry for constructors
model_spec_registry: Registry[ModelSpec] = Registry("model_spec")
embedder_registry: Registry[Callable[..., Embedder]] = Registry("embedder")


def register_model(spec: ModelSpec) -> Callable[[Callable[..., Embedder]], Callable[..., Embedder]]:
    """Register both the ModelSpec and an embedder factory under ``spec.name``."""

    def decorator(factory: Callable[..., Embedder]) -> Callable[..., Embedder]:
        model_spec_registry.register_instance(spec.name, spec)
        embedder_registry.register_instance(spec.name, factory)
        return factory

    return decorator


def get_model_spec(name: str) -> ModelSpec:
    if not model_spec_registry.contains(name):
        available = ", ".join(model_spec_registry.keys()) or "(none)"
        raise ConfigurationError(f"Unknown embedding model '{name}'. Available: {available}")
    return model_spec_registry.get(name)


def get_embedder(name: str, **kwargs: Any) -> Embedder:
    """Instantiate a registered embedder by name.

    Parameters
    ----------
    name:
        Registered model key (e.g. ``"bge-small-en-v1.5"``).
    **kwargs:
        Override default ModelSpec fields or backend options
        (``device``, ``cache_dir``, ``batch_size``, …).
    """
    if not embedder_registry.contains(name):
        available = ", ".join(embedder_registry.keys()) or "(none)"
        raise ConfigurationError(f"Unknown embedder '{name}'. Available: {available}")

    spec = get_model_spec(name)
    factory = embedder_registry.get(name)

    # Merge spec defaults with caller overrides
    init_kwargs: dict[str, Any] = {
        "spec": spec,
        "device": kwargs.pop("device", "cpu"),
        "batch_size": kwargs.pop("batch_size", spec.batch_size),
        **spec.backend_kwargs,
        **kwargs,
    }
    logger.info("Creating embedder", model=name, dimension=spec.dimension, device=init_kwargs["device"])
    try:
        return factory(**init_kwargs)
    except Exception as exc:
        raise EmbeddingError(
            f"Failed to create embedder '{name}': {exc}",
            details={"name": name, "kwargs": init_kwargs},
        ) from exc
