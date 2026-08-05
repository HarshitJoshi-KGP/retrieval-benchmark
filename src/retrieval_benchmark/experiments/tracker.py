"""Experiment tracking: IDs, config hashing, reproducibility snapshots, artifacts."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

from retrieval_benchmark.core.exceptions import ExperimentError
from retrieval_benchmark.core.result import ExperimentResult
from retrieval_benchmark.utils.hardware import HardwareInfo, collect_hardware_info
from retrieval_benchmark.utils.logging import bind_experiment, get_logger
from retrieval_benchmark.utils.seed import set_global_seed

logger = get_logger(__name__)


def _stable_hash(obj: Any) -> str:
    """Deterministic SHA-256 hash of a JSON-serializable object."""
    payload = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class ExperimentTracker:
    """Tracks a single experiment run end-to-end.

    Responsibilities
    ----------------
    - Generate unique experiment IDs
    - Hash configuration for deduplication / lookup
    - Record hardware, software versions, git state
    - Bind structured logging context
    - Manage artifact paths under a versioned layout
    - Produce a final ExperimentResult
    """

    def __init__(
        self,
        config: dict[str, Any],
        *,
        artifacts_root: str | Path = "artifacts",
        seed: int = 42,
        experiment_id: str | None = None,
    ) -> None:
        self.config = config
        self.config_hash = _stable_hash(config)
        self.seed = seed
        self.artifacts_root = Path(artifacts_root)
        self.experiment_id = experiment_id or f"exp_{self.config_hash}_{uuid.uuid4().hex[:8]}"
        self._start_time: float | None = None
        self._hardware: HardwareInfo | None = None
        self._artifact_paths: list[str] = []
        self._metadata: dict[str, Any] = {}

    def start(self) -> None:
        """Begin the experiment: seed RNGs, collect hardware, bind logging."""
        set_global_seed(self.seed)
        self._hardware = collect_hardware_info()
        self._start_time = time.perf_counter()
        bind_experiment(
            self.experiment_id,
            config_hash=self.config_hash,
            seed=self.seed,
        )
        logger.info(
            "Experiment started",
            experiment_id=self.experiment_id,
            config_hash=self.config_hash,
            seed=self.seed,
        )

    def artifact_dir(self, kind: str) -> Path:
        """Return (and create) a directory for a given artifact kind.

        kind ∈ {"datasets", "embeddings", "indexes", "benchmarks", "reports"}
        """
        path = self.artifacts_root / kind / self.experiment_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def register_artifact(self, path: str | Path, *, kind: str | None = None) -> None:
        """Record that an artifact was produced."""
        p = str(path)
        self._artifact_paths.append(p)
        logger.debug("Artifact registered", path=p, kind=kind)

    def write_config_snapshot(self) -> Path:
        """Persist the exact config used for this run."""
        out = self.artifact_dir("benchmarks") / "config.yaml"
        with open(out, "w") as f:
            yaml.safe_dump(self.config, f, default_flow_style=False, sort_keys=False)
        self.register_artifact(out, kind="benchmarks")
        return out

    def write_metadata(self, extra: dict[str, Any] | None = None) -> Path:
        """Write a metadata.json describing how this experiment was generated."""
        if self._hardware is None:
            raise ExperimentError("Cannot write metadata before start()")

        meta = {
            "experiment_id": self.experiment_id,
            "config_hash": self.config_hash,
            "seed": self.seed,
            "hardware": self._hardware.to_dict(),
            "artifacts": list(self._artifact_paths),
            **(extra or {}),
            **self._metadata,
        }
        out = self.artifact_dir("benchmarks") / "metadata.json"
        with open(out, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        self.register_artifact(out, kind="benchmarks")
        return out

    def add_metadata(self, **kwargs: Any) -> None:
        self._metadata.update(kwargs)

    def finish(
        self,
        retrieval_results: list[Any] | None = None,
        *,
        extra_metadata: dict[str, Any] | None = None,
    ) -> ExperimentResult:
        """Finalize the experiment and return an ExperimentResult."""
        if self._start_time is None or self._hardware is None:
            raise ExperimentError("finish() called before start()")

        wall_time = time.perf_counter() - self._start_time
        self.write_config_snapshot()
        self.write_metadata(extra=extra_metadata)

        result = ExperimentResult(
            experiment_id=self.experiment_id,
            config_hash=self.config_hash,
            retrieval_results=tuple(retrieval_results or []),
            git_sha=self._hardware.git_sha,
            git_branch=self._hardware.git_branch,
            python_version=self._hardware.python_version,
            torch_version=self._hardware.torch_version,
            cuda_version=self._hardware.cuda_version,
            faiss_version=self._hardware.faiss_version,
            platform=self._hardware.platform,
            cpu_model=self._hardware.cpu_model,
            gpu_model=self._hardware.gpu_model,
            ram_gb=self._hardware.ram_gb,
            seed=self.seed,
            wall_time_s=round(wall_time, 3),
            artifacts=tuple(self._artifact_paths),
            metadata=self._metadata,
        )

        # Persist the full result
        result_path = self.artifact_dir("benchmarks") / "result.json"
        with open(result_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2, default=str)
        self.register_artifact(result_path, kind="benchmarks")

        logger.info(
            "Experiment finished",
            experiment_id=self.experiment_id,
            wall_time_s=result.wall_time_s,
            n_retrieval_results=len(result.retrieval_results),
        )
        return result
