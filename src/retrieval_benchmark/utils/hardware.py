"""Hardware and software environment introspection for reproducibility."""

from __future__ import annotations

import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any

import psutil

from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    """Snapshot of the machine and key library versions."""

    python_version: str
    platform: str
    cpu_model: str
    cpu_count: int
    ram_gb: float
    gpu_model: str | None
    gpu_count: int
    cuda_version: str | None
    torch_version: str | None
    faiss_version: str | None
    numpy_version: str
    git_sha: str | None
    git_branch: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _git_info() -> tuple[str | None, str | None]:
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        branch = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        return sha, branch
    except Exception:
        return None, None


def _cpu_model() -> str:
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        return platform.processor() or "unknown"
    except Exception:
        return "unknown"


def _gpu_info() -> tuple[str | None, int, str | None]:
    """Return (gpu_model, gpu_count, cuda_version)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None, 0, None
        count = torch.cuda.device_count()
        model = torch.cuda.get_device_name(0) if count > 0 else None
        cuda_ver = getattr(torch.version, "cuda", None)
        return model, count, cuda_ver
    except ImportError:
        return None, 0, None


def _lib_version(name: str) -> str | None:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", None)
    except ImportError:
        return None


def collect_hardware_info() -> HardwareInfo:
    """Collect a full hardware + software snapshot."""
    git_sha, git_branch = _git_info()
    gpu_model, gpu_count, cuda_version = _gpu_info()

    info = HardwareInfo(
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        cpu_model=_cpu_model(),
        cpu_count=psutil.cpu_count(logical=True) or 1,
        ram_gb=round(psutil.virtual_memory().total / (1024**3), 2),
        gpu_model=gpu_model,
        gpu_count=gpu_count,
        cuda_version=cuda_version,
        torch_version=_lib_version("torch"),
        faiss_version=_lib_version("faiss"),
        numpy_version=_lib_version("numpy") or "unknown",
        git_sha=git_sha,
        git_branch=git_branch,
    )
    logger.debug("Hardware info collected", **info.to_dict())
    return info
