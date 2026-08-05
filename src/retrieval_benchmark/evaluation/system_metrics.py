"""System-level metrics: latency percentiles, throughput, memory."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import psutil

from retrieval_benchmark.core.result import QueryResult, SystemMetrics


def compute_system_metrics(
    query_results: Sequence[QueryResult],
    *,
    total_time_s: float | None = None,
    index_size_mb: float | None = None,
    index_build_time_s: float | None = None,
    embedding_time_s: float | None = None,
    peak_memory_mb: float | None = None,
) -> SystemMetrics:
    """Aggregate per-query latencies into system metrics.

    If ``total_time_s`` is not provided, it is estimated from the sum of
    per-query latencies (which may overestimate for batched search).
    """
    latencies = np.array([qr.latency_ms for qr in query_results], dtype=np.float64)
    n = len(latencies)

    if n == 0:
        return SystemMetrics(
            latency_mean_ms=0.0,
            latency_p50_ms=0.0,
            latency_p95_ms=0.0,
            latency_p99_ms=0.0,
            latency_std_ms=0.0,
            qps=0.0,
            total_queries=0,
            total_time_s=0.0,
            peak_memory_mb=peak_memory_mb or _current_memory_mb(),
            index_size_mb=index_size_mb,
            index_build_time_s=index_build_time_s,
            embedding_time_s=embedding_time_s,
        )

    if total_time_s is None:
        total_time_s = float(latencies.sum() / 1000.0)

    qps = n / total_time_s if total_time_s > 0 else 0.0

    return SystemMetrics(
        latency_mean_ms=float(np.mean(latencies)),
        latency_p50_ms=float(np.percentile(latencies, 50)),
        latency_p95_ms=float(np.percentile(latencies, 95)),
        latency_p99_ms=float(np.percentile(latencies, 99)),
        latency_std_ms=float(np.std(latencies)),
        qps=qps,
        total_queries=n,
        total_time_s=total_time_s,
        peak_memory_mb=peak_memory_mb or _current_memory_mb(),
        index_size_mb=index_size_mb,
        index_build_time_s=index_build_time_s,
        embedding_time_s=embedding_time_s,
    )


def _current_memory_mb() -> float:
    try:
        proc = psutil.Process()
        return proc.memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0
