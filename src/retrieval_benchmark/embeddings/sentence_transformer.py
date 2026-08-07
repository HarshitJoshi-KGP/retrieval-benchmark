"""SentenceTransformers-backed embedder with caching and model-registry integration."""

from __future__ import annotations

from typing import Any

import numpy as np

from retrieval_benchmark.core.exceptions import EmbeddingError
from retrieval_benchmark.embeddings.cache import EmbeddingCache
from retrieval_benchmark.embeddings.registry import ModelSpec, register_model
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


class SentenceTransformerEmbedder:
    """Embedder implementation using the ``sentence-transformers`` library.

    Satisfies the ``Embedder`` protocol:
    - ``name``, ``dimension``
    - ``embed_documents(texts)``
    - ``embed_queries(texts)``
    """

    def __init__(
        self,
        spec: ModelSpec,
        *,
        device: str = "cpu",
        batch_size: int | None = None,
        cache_dir: str | None = None,
        use_cache: bool = True,
        **backend_kwargs: Any,
    ) -> None:
        self.spec = spec
        self.name = spec.name
        self.dimension = spec.dimension
        self.device = device
        self.batch_size = batch_size or spec.batch_size
        self._model = None  # lazy load
        self._backend_kwargs = backend_kwargs

        self._cache: EmbeddingCache | None = None
        if use_cache:
            self._cache = EmbeddingCache(
                model_name=spec.model_name_or_path,
                dimension=spec.dimension,
                cache_dir=cache_dir,
            )

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is required for dense embeddings. "
                "Install with: pip install 'retrieval-benchmark[dense]'"
            ) from exc

        logger.info(
            "Loading SentenceTransformer model",
            model=self.spec.model_name_or_path,
            device=self.device,
        )
        self._model = SentenceTransformer(
            self.spec.model_name_or_path,
            device=self.device,
            **self._backend_kwargs,
        )
        # Sanity-check dimension when possible
        try:
            reported = self._model.get_sentence_embedding_dimension()
            if reported is not None and reported != self.dimension:
                logger.warning(
                    "Model dimension mismatch",
                    spec=self.dimension,
                    actual=reported,
                )
                # Trust the live model
                object.__setattr__(self, "dimension", reported)
        except Exception:
            pass
        return self._model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_documents(
        self, texts: list[str], *, batch_size: int | None = None
    ) -> np.ndarray:
        prefixed = [self.spec.apply_document_prefix(t) for t in texts]
        return self._embed(prefixed, batch_size=batch_size)

    def embed_queries(
        self, texts: list[str], *, batch_size: int | None = None
    ) -> np.ndarray:
        prefixed = [self.spec.apply_query_prefix(t) for t in texts]
        return self._embed(prefixed, batch_size=batch_size)

    def _embed(
        self, texts: list[str], *, batch_size: int | None = None
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        bs = batch_size or self.batch_size
        cache = self._cache

        # Check cache
        if cache is not None:
            cached, missing_idx = cache.get_batch(texts)
            if not missing_idx:
                return np.stack([c for c in cached if c is not None])  # type: ignore[arg-type]

            # Encode only missing
            to_encode = [texts[i] for i in missing_idx]
            model = self._ensure_model()
            new_embs = model.encode(
                to_encode,
                batch_size=bs,
                show_progress_bar=len(to_encode) > 64,
                convert_to_numpy=True,
                normalize_embeddings=self.spec.normalize,
            )
            new_embs = np.asarray(new_embs, dtype=np.float32)
            cache.put_batch(to_encode, new_embs)

            # Reconstruct full matrix
            out = np.zeros((len(texts), self.dimension), dtype=np.float32)
            miss_pos = 0
            for i in range(len(texts)):
                if cached[i] is not None:
                    out[i] = cached[i]  # type: ignore[index]
                else:
                    out[i] = new_embs[miss_pos]
                    miss_pos += 1
            return out

        # No cache
        model = self._ensure_model()
        embs = model.encode(
            texts,
            batch_size=bs,
            show_progress_bar=len(texts) > 64,
            convert_to_numpy=True,
            normalize_embeddings=self.spec.normalize,
        )
        return np.asarray(embs, dtype=np.float32)


# ---------------------------------------------------------------------------
# Register standard models used in this project
# ---------------------------------------------------------------------------

# BAAI/bge-small-en-v1.5
@register_model(
    ModelSpec(
        name="bge-small-en-v1.5",
        model_name_or_path="BAAI/bge-small-en-v1.5",
        dimension=384,
        normalize=True,
        batch_size=64,
        max_length=512,
        pooling="cls",
        query_prefix="",
        document_prefix="",
    )
)
def _bge_small(**kwargs: Any) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(**kwargs)


# BAAI/bge-base-en-v1.5
@register_model(
    ModelSpec(
        name="bge-base-en-v1.5",
        model_name_or_path="BAAI/bge-base-en-v1.5",
        dimension=768,
        normalize=True,
        batch_size=32,
        max_length=512,
        pooling="cls",
    )
)
def _bge_base(**kwargs: Any) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(**kwargs)


# intfloat/e5-base-v2  (requires prefixes)
@register_model(
    ModelSpec(
        name="e5-base-v2",
        model_name_or_path="intfloat/e5-base-v2",
        dimension=768,
        normalize=True,
        batch_size=32,
        max_length=512,
        pooling="mean",
        query_prefix="query: ",
        document_prefix="passage: ",
    )
)
def _e5_base(**kwargs: Any) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(**kwargs)


# sentence-transformers/all-MiniLM-L6-v2
@register_model(
    ModelSpec(
        name="all-MiniLM-L6-v2",
        model_name_or_path="sentence-transformers/all-MiniLM-L6-v2",
        dimension=384,
        normalize=True,
        batch_size=64,
        max_length=256,
        pooling="mean",
    )
)
def _minilm(**kwargs: Any) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(**kwargs)


# Short aliases matching config names
@register_model(
    ModelSpec(
        name="bge-small",
        model_name_or_path="BAAI/bge-small-en-v1.5",
        dimension=384,
        normalize=True,
        batch_size=64,
        pooling="cls",
    )
)
def _bge_small_alias(**kwargs: Any) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(**kwargs)


@register_model(
    ModelSpec(
        name="bge-base",
        model_name_or_path="BAAI/bge-base-en-v1.5",
        dimension=768,
        normalize=True,
        batch_size=32,
        pooling="cls",
    )
)
def _bge_base_alias(**kwargs: Any) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(**kwargs)
