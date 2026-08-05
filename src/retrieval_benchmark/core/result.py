"""Immutable hierarchical result data model.

ExperimentResult
└── RetrievalResult (one per retriever / config)
    ├── MetricResult (aggregated IR + system metrics)
    ├── SystemMetrics
    └── QueryResult (per-query)
        └── RankedDocument (per retrieved doc)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class RankedDocument:
    """A single document in a ranked list for one query."""

    doc_id: str
    rank: int
    score: float
    text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class QueryResult:
    """Retrieval outcome for a single query."""

    query_id: str
    query_text: str | None
    ranked_docs: tuple[RankedDocument, ...]
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ranked_docs"] = [rd.to_dict() for rd in self.ranked_docs]
        return d

    @property
    def top_k(self) -> int:
        return len(self.ranked_docs)


@dataclass(frozen=True, slots=True)
class MetricResult:
    """Computed value of a single metric (possibly with per-query breakdown)."""

    name: str
    value: float
    per_query: dict[str, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SystemMetrics:
    """Resource and performance measurements for a retrieval run."""

    # Latency
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_std_ms: float

    # Throughput
    qps: float
    total_queries: int
    total_time_s: float

    # Resources
    peak_memory_mb: float
    index_size_mb: float | None = None
    index_build_time_s: float | None = None
    embedding_time_s: float | None = None

    # Hardware snapshot (optional, filled by tracker)
    cpu_percent: float | None = None
    gpu_memory_mb: float | None = None
    gpu_utilization: float | None = None

    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Full outcome of one retriever configuration on one dataset slice."""

    retriever_name: str
    dataset_name: str
    corpus_size: int
    top_k: int
    query_results: tuple[QueryResult, ...]
    metrics: tuple[MetricResult, ...]
    system: SystemMetrics
    config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "retriever_name": self.retriever_name,
            "dataset_name": self.dataset_name,
            "corpus_size": self.corpus_size,
            "top_k": self.top_k,
            "query_results": [qr.to_dict() for qr in self.query_results],
            "metrics": [m.to_dict() for m in self.metrics],
            "system": self.system.to_dict(),
            "config": self.config,
            "metadata": self.metadata,
        }

    def metric_dict(self) -> dict[str, float]:
        """Convenience: metric name → scalar value."""
        return {m.name: m.value for m in self.metrics}


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """Top-level container for one complete experiment run."""

    experiment_id: str
    config_hash: str
    created_at: str = field(default_factory=_utc_now)
    retrieval_results: tuple[RetrievalResult, ...] = field(default_factory=tuple)
    # Reproducibility snapshot
    git_sha: str | None = None
    git_branch: str | None = None
    python_version: str | None = None
    torch_version: str | None = None
    cuda_version: str | None = None
    faiss_version: str | None = None
    platform: str | None = None
    cpu_model: str | None = None
    gpu_model: str | None = None
    ram_gb: float | None = None
    seed: int | None = None
    wall_time_s: float | None = None
    artifacts: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "config_hash": self.config_hash,
            "created_at": self.created_at,
            "retrieval_results": [rr.to_dict() for rr in self.retrieval_results],
            "git_sha": self.git_sha,
            "git_branch": self.git_branch,
            "python_version": self.python_version,
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "faiss_version": self.faiss_version,
            "platform": self.platform,
            "cpu_model": self.cpu_model,
            "gpu_model": self.gpu_model,
            "ram_gb": self.ram_gb,
            "seed": self.seed,
            "wall_time_s": self.wall_time_s,
            "artifacts": list(self.artifacts),
            "metadata": self.metadata,
        }

    def summary_metrics(self) -> list[dict[str, Any]]:
        """Flat list of metric rows useful for CSV / DataFrame export."""
        rows: list[dict[str, Any]] = []
        for rr in self.retrieval_results:
            base = {
                "experiment_id": self.experiment_id,
                "retriever": rr.retriever_name,
                "dataset": rr.dataset_name,
                "corpus_size": rr.corpus_size,
                "top_k": rr.top_k,
            }
            for name, value in rr.metric_dict().items():
                rows.append({**base, "metric": name, "value": value})
            # Attach key system metrics
            rows.append({**base, "metric": "latency_p50_ms", "value": rr.system.latency_p50_ms})
            rows.append({**base, "metric": "qps", "value": rr.system.qps})
            rows.append({**base, "metric": "peak_memory_mb", "value": rr.system.peak_memory_mb})
        return rows
