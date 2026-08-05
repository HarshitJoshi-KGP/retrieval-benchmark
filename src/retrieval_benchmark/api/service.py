"""Business logic for API endpoints (keeps routes thin)."""

from __future__ import annotations

import time
from typing import Any

from retrieval_benchmark import __version__
from retrieval_benchmark.api.schemas import (
    BenchmarkRequest,
    BenchmarkResponse,
    BenchmarkRunResult,
    HealthResponse,
    MetricValue,
    MetricsResponse,
    RankedDocResponse,
    SearchRequest,
    SearchResponse,
    SystemMetricsResponse,
)
from retrieval_benchmark.data import get_dataset
from retrieval_benchmark.data.base import Query
from retrieval_benchmark.evaluation import compute_system_metrics, evaluate, metric_registry
from retrieval_benchmark.experiments.tracker import ExperimentTracker
from retrieval_benchmark.retrievers import get_retriever, retriever_registry
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)

# Simple in-memory cache of indexed retrievers keyed by config fingerprint
_index_cache: dict[str, Any] = {}


def _cache_key(retriever: str, dataset: str, corpus_size: int | None, **kwargs: Any) -> str:
    parts = [retriever, dataset, str(corpus_size)]
    for k in sorted(kwargs):
        parts.append(f"{k}={kwargs[k]}")
    return "|".join(parts)


def _build_retriever(
    name: str,
    *,
    embedder: str = "mock-384",
    index: str = "numpy_flat",
    fusion: str = "rrf",
):
    if name == "dense":
        return get_retriever("dense", embedder=embedder, index=index)
    if name == "hybrid":
        return get_retriever(
            "hybrid",
            sparse="bm25",
            dense="dense",
            fusion=fusion,
            dense_kwargs={"embedder": embedder, "index": index},
        )
    return get_retriever(name)


def search(req: SearchRequest) -> SearchResponse:
    dataset_name = req.dataset or "synthetic-scifact"
    ds = get_dataset(
        dataset_name,
        corpus_size=req.corpus_size,
        seed=req.seed,
    )

    key = _cache_key(
        req.retriever,
        dataset_name,
        req.corpus_size,
        embedder=req.embedder,
        index=req.index,
        fusion=req.fusion,
        seed=req.seed,
    )

    if key not in _index_cache:
        retriever = _build_retriever(
            req.retriever,
            embedder=req.embedder,
            index=req.index,
            fusion=req.fusion,
        )
        retriever.index(ds.corpus)
        _index_cache[key] = retriever
    else:
        retriever = _index_cache[key]

    query = Query(query_id="api_q", text=req.query)
    t0 = time.perf_counter()
    results = retriever.search([query], top_k=req.top_k)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    qr = results[0]
    return SearchResponse(
        query=req.query,
        retriever=getattr(retriever, "name", req.retriever),
        top_k=req.top_k,
        results=[
            RankedDocResponse(
                doc_id=rd.doc_id,
                rank=rd.rank,
                score=rd.score,
                text=rd.text,
            )
            for rd in qr.ranked_docs
        ],
        latency_ms=latency_ms,
    )


def run_benchmark(req: BenchmarkRequest) -> BenchmarkResponse:
    config = req.model_dump()
    tracker = ExperimentTracker(config, seed=req.seed)
    tracker.start()

    run_results: list[BenchmarkRunResult] = []

    for corpus_size in req.corpus_sizes:
        ds = get_dataset(req.dataset, corpus_size=corpus_size, seed=req.seed)

        for ret_name in req.retrievers:
            retriever = _build_retriever(
                ret_name,
                embedder=req.embedder,
                index=req.index,
                fusion=req.fusion,
            )
            t0 = time.perf_counter()
            retriever.index(ds.corpus)
            build_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            query_results = retriever.search(ds.queries, top_k=req.top_k)
            search_time = time.perf_counter() - t1

            metrics = evaluate(query_results, ds.qrels, metric_names=req.metrics)
            emb_time = getattr(retriever, "embedding_time_s", None)
            index_size = getattr(retriever, "index_size_bytes", None)
            index_size_mb = index_size / (1024 * 1024) if index_size else None

            sys_m = compute_system_metrics(
                query_results,
                total_time_s=search_time,
                index_build_time_s=build_time,
                embedding_time_s=emb_time,
                index_size_mb=index_size_mb,
            )

            run_results.append(
                BenchmarkRunResult(
                    retriever=getattr(retriever, "name", ret_name),
                    dataset=ds.name,
                    corpus_size=ds.corpus_size,
                    top_k=req.top_k,
                    metrics=[MetricValue(name=m.name, value=m.value) for m in metrics],
                    system=SystemMetricsResponse(
                        latency_p50_ms=sys_m.latency_p50_ms,
                        latency_p95_ms=sys_m.latency_p95_ms,
                        latency_mean_ms=sys_m.latency_mean_ms,
                        qps=sys_m.qps,
                        peak_memory_mb=sys_m.peak_memory_mb,
                        index_build_time_s=sys_m.index_build_time_s,
                        embedding_time_s=sys_m.embedding_time_s,
                    ),
                )
            )

    exp = tracker.finish()
    return BenchmarkResponse(
        experiment_id=exp.experiment_id,
        config_hash=exp.config_hash,
        results=run_results,
        wall_time_s=exp.wall_time_s,
    )


def health() -> HealthResponse:
    # Trigger registrations
    from retrieval_benchmark import data as _data  # noqa: F401
    from retrieval_benchmark import embeddings as _emb  # noqa: F401
    from retrieval_benchmark import indexes as _idx  # noqa: F401
    from retrieval_benchmark import retrievers as _ret  # noqa: F401

    from retrieval_benchmark.data.registry import dataset_registry
    from retrieval_benchmark.embeddings.registry import embedder_registry
    from retrieval_benchmark.indexes.registry import index_registry

    return HealthResponse(
        status="ok",
        version=__version__,
        registered_retrievers=retriever_registry.keys(),
        registered_datasets=dataset_registry.keys(),
        registered_embedders=embedder_registry.keys(),
        registered_indexes=index_registry.keys(),
    )


def list_metrics() -> MetricsResponse:
    from retrieval_benchmark import evaluation as _ev  # noqa: F401

    return MetricsResponse(
        available_metrics=metric_registry.keys(),
        system={},
    )
