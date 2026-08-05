"""Artifact management helpers."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


class ArtifactStore:
    """Simple versioned artifact store under a root directory.

    Layout
    ------
    root/
      datasets/{name}/
      embeddings/{model}/{hash}/
      indexes/{name}/{hash}/
      benchmarks/{experiment_id}/
      reports/{experiment_id}/
    """

    KINDS = ("datasets", "embeddings", "indexes", "benchmarks", "reports")

    def __init__(self, root: str | Path = "artifacts") -> None:
        self.root = Path(root)
        for kind in self.KINDS:
            (self.root / kind).mkdir(parents=True, exist_ok=True)

    def path_for(self, kind: str, *parts: str) -> Path:
        if kind not in self.KINDS:
            raise ValueError(f"Unknown artifact kind '{kind}'. Expected one of {self.KINDS}")
        p = self.root / kind
        for part in parts:
            p = p / part
        p.mkdir(parents=True, exist_ok=True)
        return p

    def write_metadata(
        self,
        directory: Path,
        *,
        config_hash: str | None = None,
        experiment_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        meta = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config_hash": config_hash,
            "experiment_id": experiment_id,
            **(extra or {}),
        }
        out = directory / "metadata.json"
        out.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return out

    def copy_file(self, src: str | Path, dest_dir: Path, name: str | None = None) -> Path:
        src = Path(src)
        dest = dest_dir / (name or src.name)
        shutil.copy2(src, dest)
        logger.debug("Artifact copied", src=str(src), dest=str(dest))
        return dest
