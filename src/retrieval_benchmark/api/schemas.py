"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Query text")
    retriever: str = Field("bm25", description="Retriever name: bm25 | dense | hybrid")
    top_k: int = Field(10, ge=1, le=1000)
    dataset: str | None = Field(
        None,
        description="Optional dataset name to index against (uses synthetic if omitted)",
    )
    corpus_size: int | None = Field(None, ge=1)
    embedder: str = Field("mock-384", description="Embedding model for dense/hybrid")
    index: str = Field("numpy_flat", description="ANN index for dense/hybrid")
    fusion: str = Field("rrf", description="Fusion method for hybrid")
    seed: int = Field(42)


class RankedDocResponse(BaseModel):
    doc_id: str
    rank: int
    score: float
    text: str | None = None


class SearchResponse(BaseModel):
    query: str
    retriever: str
    top_k: int
    results: list[RankedDocResponse]
    latency_ms: float


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

class BenchmarkRequest(BaseModel):
    dataset: str = Field("synthetic-scifact")
    retrievers: list[str] = Field(default_factory=lambda: ["bm25", "dense"])
    corpus_sizes: list[int] = Field(default_factory=lambda: [50])
    top_k: int = Field(10, ge=1, le=1000)
    embedder: str = Field("mock-384")
    index: str = Field("numpy_flat")
    fusion: str = Field("rrf")
    metrics: list[str] = Field(
        default_factory=lambda: ["recall@10", "mrr", "ndcg@10", "map"]
    )
    seed: int = Field(42)


class MetricValue(BaseModel):
    name: str
    value: float


class SystemMetricsResponse(BaseModel):
    latency_p50_ms: float
    latency_p95_ms: float
    latency_mean_ms: float
    qps: float
    peak_memory_mb: float
    index_build_time_s: float | None = None
    embedding_time_s: float | None = None


class BenchmarkRunResult(BaseModel):
    retriever: str
    dataset: str
    corpus_size: int
    top_k: int
    metrics: list[MetricValue]
    system: SystemMetricsResponse


class BenchmarkResponse(BaseModel):
    experiment_id: str
    config_hash: str
    results: list[BenchmarkRunResult]
    wall_time_s: float | None = None


# ---------------------------------------------------------------------------
# Health / Metrics
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    version: str
    registered_retrievers: list[str]
    registered_datasets: list[str]
    registered_embedders: list[str]
    registered_indexes: list[str]


class MetricsResponse(BaseModel):
    available_metrics: list[str]
    system: dict[str, Any] = Field(default_factory=dict)
