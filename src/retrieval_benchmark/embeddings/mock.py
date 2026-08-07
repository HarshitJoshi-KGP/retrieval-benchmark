"""Deterministic mock embedder for unit tests (no model download)."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from retrieval_benchmark.embeddings.registry import ModelSpec, register_model


class MockEmbedder:
    """Hash-based deterministic embedder.

    Produces unit-norm vectors of the declared dimension so that
    downstream index / retrieval tests can run offline.
    """

    def __init__(
        self,
        spec: ModelSpec,
        *,
        device: str = "cpu",
        batch_size: int | None = None,
        **_kwargs: Any,
    ) -> None:
        self.spec = spec
        self.name = spec.name
        self.dimension = spec.dimension
        self.device = device
        self.batch_size = batch_size or spec.batch_size

    def embed_documents(
        self, texts: list[str], *, batch_size: int | None = None
    ) -> np.ndarray:
        prefixed = [self.spec.apply_document_prefix(t) for t in texts]
        return self._embed(prefixed)

    def embed_queries(
        self, texts: list[str], *, batch_size: int | None = None
    ) -> np.ndarray:
        prefixed = [self.spec.apply_query_prefix(t) for t in texts]
        return self._embed(prefixed)

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, t in enumerate(texts):
            h = hashlib.sha256(t.encode("utf-8")).digest()
            # Expand hash bytes into a float vector
            rng = np.random.RandomState(int.from_bytes(h[:4], "little"))
            vec = rng.randn(self.dimension).astype(np.float32)
            if self.spec.normalize:
                norm = np.linalg.norm(vec) + 1e-9
                vec = vec / norm
            out[i] = vec
        return out


@register_model(
    ModelSpec(
        name="mock-384",
        model_name_or_path="mock/mock-384",
        dimension=384,
        normalize=True,
        batch_size=64,
    )
)
def _mock_384(**kwargs: Any) -> MockEmbedder:
    return MockEmbedder(**kwargs)


@register_model(
    ModelSpec(
        name="mock-768",
        model_name_or_path="mock/mock-768",
        dimension=768,
        normalize=True,
        batch_size=32,
        query_prefix="query: ",
        document_prefix="passage: ",
    )
)
def _mock_768(**kwargs: Any) -> MockEmbedder:
    return MockEmbedder(**kwargs)
