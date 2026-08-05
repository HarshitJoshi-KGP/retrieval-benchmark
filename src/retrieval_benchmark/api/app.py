"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException

from retrieval_benchmark import __version__
from retrieval_benchmark.api import service
from retrieval_benchmark.api.schemas import (
    BenchmarkRequest,
    BenchmarkResponse,
    HealthResponse,
    MetricsResponse,
    SearchRequest,
    SearchResponse,
)
from retrieval_benchmark.core.exceptions import RetrievalBenchmarkError
from retrieval_benchmark.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging(level="INFO")
    logger.info("Retrieval Benchmark API starting", version=__version__)
    # Eagerly import registries
    service.health()
    yield
    logger.info("Retrieval Benchmark API shutting down")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Retrieval System Benchmark API",
        description=(
            "Research-grade API for sparse, dense, and hybrid retrieval "
            "benchmarking and ad-hoc search."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health_endpoint() -> HealthResponse:
        return service.health()

    @app.get("/metrics", response_model=MetricsResponse, tags=["ops"])
    def metrics_endpoint() -> MetricsResponse:
        return service.list_metrics()

    @app.post("/search", response_model=SearchResponse, tags=["retrieval"])
    def search_endpoint(req: SearchRequest) -> SearchResponse:
        try:
            return service.search(req)
        except RetrievalBenchmarkError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Search failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/benchmark", response_model=BenchmarkResponse, tags=["benchmark"])
    def benchmark_endpoint(req: BenchmarkRequest) -> BenchmarkResponse:
        try:
            return service.run_benchmark(req)
        except RetrievalBenchmarkError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Benchmark failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


# ASGI entrypoint: uvicorn retrieval_benchmark.api.app:app
app = create_app()
