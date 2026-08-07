"""ANN index backends."""

from retrieval_benchmark.indexes.registry import index_registry, get_index

# Side-effect: register concrete indexes
from retrieval_benchmark.indexes import faiss_flat as _flat  # noqa: F401
from retrieval_benchmark.indexes import faiss_ivf as _ivf  # noqa: F401
from retrieval_benchmark.indexes import faiss_hnsw as _hnsw  # noqa: F401
from retrieval_benchmark.indexes import numpy_flat as _np  # noqa: F401

__all__ = ["index_registry", "get_index"]
