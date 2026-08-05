"""Unit tests for the FastAPI service."""

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from retrieval_benchmark.api.app import create_app


@pytest.fixture(scope="module")
def client():
    app = create_app()
    with TestClient(app) as c:
        yield c


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "bm25" in data["registered_retrievers"]
    assert "dense" in data["registered_retrievers"]
    assert "hybrid" in data["registered_retrievers"]
    assert len(data["registered_datasets"]) >= 1


def test_metrics(client: TestClient):
    r = client.get("/metrics")
    assert r.status_code == 200
    data = r.json()
    assert "recall@10" in data["available_metrics"]
    assert "mrr" in data["available_metrics"]


def test_search_bm25(client: TestClient):
    r = client.post(
        "/search",
        json={
            "query": "cat mat science",
            "retriever": "bm25",
            "top_k": 5,
            "dataset": "synthetic-scifact",
            "corpus_size": 50,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["query"] == "cat mat science"
    assert len(data["results"]) <= 5
    assert data["latency_ms"] >= 0


def test_search_dense(client: TestClient):
    r = client.post(
        "/search",
        json={
            "query": "topic research",
            "retriever": "dense",
            "top_k": 3,
            "dataset": "synthetic-scifact",
            "corpus_size": 40,
            "embedder": "mock-384",
            "index": "numpy_flat",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert len(data["results"]) <= 3


def test_benchmark(client: TestClient):
    r = client.post(
        "/benchmark",
        json={
            "dataset": "synthetic-scifact",
            "retrievers": ["bm25", "dense"],
            "corpus_sizes": [30],
            "top_k": 5,
            "embedder": "mock-384",
            "index": "numpy_flat",
            "metrics": ["recall@5", "mrr"],
            "seed": 0,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert "experiment_id" in data
    assert len(data["results"]) == 2
    for run in data["results"]:
        assert run["corpus_size"] <= 30
        assert len(run["metrics"]) == 2
        assert run["system"]["qps"] >= 0
