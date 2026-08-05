"""Unit tests for ExperimentTracker."""

import json
from pathlib import Path

from retrieval_benchmark.experiments.tracker import ExperimentTracker


def test_tracker_lifecycle(tmp_path: Path):
    config = {"dataset": "scifact", "retriever": "bm25", "seed": 42}
    tracker = ExperimentTracker(
        config,
        artifacts_root=tmp_path,
        seed=42,
    )
    tracker.start()
    assert tracker.experiment_id.startswith("exp_")
    assert tracker.config_hash

    art_dir = tracker.artifact_dir("benchmarks")
    assert art_dir.exists()

    result = tracker.finish(retrieval_results=[])
    assert result.experiment_id == tracker.experiment_id
    assert result.seed == 42
    assert result.wall_time_s is not None
    assert result.python_version

    result_file = art_dir / "result.json"
    assert result_file.exists()
    data = json.loads(result_file.read_text())
    assert data["config_hash"] == tracker.config_hash
