"""CSV and JSON export helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from retrieval_benchmark.core.result import ExperimentResult, RetrievalResult
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


def export_result_json(result: ExperimentResult, path: str | Path) -> Path:
    """Write a full ExperimentResult to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2, default=str)
    logger.info("Exported experiment JSON", path=str(path))
    return path


def export_metrics_csv(
    results: Sequence[RetrievalResult] | ExperimentResult,
    path: str | Path,
    *,
    include_system: bool = True,
) -> Path:
    """Export aggregated metrics as a flat CSV suitable for pandas / papers.

    Columns: experiment_id (if available), retriever, dataset, corpus_size,
    top_k, metric, value, plus optional system metric columns.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(results, ExperimentResult):
        rows = results.summary_metrics()
        experiment_id = results.experiment_id
    else:
        rows = []
        experiment_id = None
        for rr in results:
            base = {
                "retriever": rr.retriever_name,
                "dataset": rr.dataset_name,
                "corpus_size": rr.corpus_size,
                "top_k": rr.top_k,
            }
            for name, value in rr.metric_dict().items():
                rows.append({**base, "metric": name, "value": value})
            if include_system:
                rows.append({**base, "metric": "latency_p50_ms", "value": rr.system.latency_p50_ms})
                rows.append({**base, "metric": "latency_p95_ms", "value": rr.system.latency_p95_ms})
                rows.append({**base, "metric": "qps", "value": rr.system.qps})
                rows.append({**base, "metric": "peak_memory_mb", "value": rr.system.peak_memory_mb})

    if not rows:
        # Write header-only file
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["experiment_id", "retriever", "dataset", "corpus_size", "top_k", "metric", "value"]
            )
        return path

    # Normalize keys
    fieldnames = list(rows[0].keys())
    if experiment_id and "experiment_id" not in fieldnames:
        fieldnames = ["experiment_id"] + fieldnames
        for r in rows:
            r["experiment_id"] = experiment_id

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Exported metrics CSV", path=str(path), n_rows=len(rows))
    return path


def retrieval_results_to_records(
    results: Sequence[RetrievalResult],
) -> list[dict[str, Any]]:
    """Flatten RetrievalResults into dict records for DataFrame construction."""
    records: list[dict[str, Any]] = []
    for rr in results:
        base = {
            "retriever": rr.retriever_name,
            "dataset": rr.dataset_name,
            "corpus_size": rr.corpus_size,
            "top_k": rr.top_k,
            "latency_p50_ms": rr.system.latency_p50_ms,
            "latency_p95_ms": rr.system.latency_p95_ms,
            "latency_mean_ms": rr.system.latency_mean_ms,
            "qps": rr.system.qps,
            "peak_memory_mb": rr.system.peak_memory_mb,
            "index_size_mb": rr.system.index_size_mb,
            "index_build_time_s": rr.system.index_build_time_s,
            "embedding_time_s": rr.system.embedding_time_s,
        }
        base.update(rr.metric_dict())
        records.append(base)
    return records
