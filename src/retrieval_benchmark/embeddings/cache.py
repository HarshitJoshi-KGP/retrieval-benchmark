"""Disk + memory embedding cache.

Cache keys are content-addressable: hash(model_name + text).
This allows safe reuse across experiments that share the same model and documents.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


def _text_hash(model_name: str, text: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(b"\0")
    h.update(text.encode("utf-8"))
    return h.hexdigest()


class EmbeddingCache:
    """Two-level cache: in-memory dict + optional on-disk NumPy memmap/npz.

    Parameters
    ----------
    cache_dir:
        If provided, embeddings are also written to ``cache_dir / model_name /``.
    model_name:
        Used as part of the cache key and directory layout.
    dimension:
        Embedding dimensionality (required for disk layout validation).
    """

    def __init__(
        self,
        model_name: str,
        dimension: int,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self._memory: dict[str, np.ndarray] = {}
        self._disk_root: Path | None = None
        if cache_dir is not None:
            self._disk_root = Path(cache_dir) / _safe_dir_name(model_name)
            self._disk_root.mkdir(parents=True, exist_ok=True)
            # Write a small manifest for debugging
            manifest = {
                "model_name": model_name,
                "dimension": dimension,
            }
            (self._disk_root / "manifest.json").write_text(json.dumps(manifest, indent=2))

    def get(self, text: str) -> np.ndarray | None:
        key = _text_hash(self.model_name, text)
        if key in self._memory:
            return self._memory[key]
        if self._disk_root is not None:
            path = self._disk_root / f"{key}.npy"
            if path.exists():
                arr = np.load(path)
                self._memory[key] = arr
                return arr
        return None

    def put(self, text: str, embedding: np.ndarray) -> None:
        if embedding.shape[-1] != self.dimension:
            raise ValueError(
                f"Embedding dim {embedding.shape[-1]} != expected {self.dimension}"
            )
        key = _text_hash(self.model_name, text)
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        self._memory[key] = vec
        if self._disk_root is not None:
            path = self._disk_root / f"{key}.npy"
            if not path.exists():
                np.save(path, vec)

    def get_batch(self, texts: list[str]) -> tuple[list[np.ndarray | None], list[int]]:
        """Return (embeddings_or_None, indices_of_missing)."""
        results: list[np.ndarray | None] = []
        missing: list[int] = []
        for i, t in enumerate(texts):
            emb = self.get(t)
            results.append(emb)
            if emb is None:
                missing.append(i)
        return results, missing

    def put_batch(self, texts: list[str], embeddings: np.ndarray) -> None:
        for text, emb in zip(texts, embeddings):
            self.put(text, emb)

    def stats(self) -> dict[str, Any]:
        disk_count = 0
        if self._disk_root is not None:
            disk_count = len(list(self._disk_root.glob("*.npy")))
        return {
            "model_name": self.model_name,
            "memory_entries": len(self._memory),
            "disk_entries": disk_count,
            "dimension": self.dimension,
        }


def _safe_dir_name(name: str) -> str:
    return name.replace("/", "__").replace(" ", "_")
