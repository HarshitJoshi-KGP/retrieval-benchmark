"""Parameter sweep expansion from configuration matrices.

Given a config containing list-valued fields, produce the Cartesian product
of concrete experiment configurations.
"""

from __future__ import annotations

import copy
import itertools
from typing import Any

from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


def _is_sweepable(value: Any) -> bool:
    """Lists (but not dicts or strings) are treated as sweep axes."""
    return isinstance(value, list)


def _collect_axes(cfg: dict[str, Any], prefix: str = "") -> list[tuple[str, list[Any]]]:
    """Recursively find list-valued leaves and return (dotted_path, values)."""
    axes: list[tuple[str, list[Any]]] = []
    for key, value in cfg.items():
        path = f"{prefix}.{key}" if prefix else key
        if _is_sweepable(value):
            axes.append((path, value))
        elif isinstance(value, dict):
            axes.extend(_collect_axes(value, path))
    return axes


def _set_path(cfg: dict[str, Any], path: str, value: Any) -> None:
    """Set a dotted path in a nested dict."""
    parts = path.split(".")
    cursor = cfg
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value


def expand_sweep(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a config with list-valued fields into concrete configs.

    Example
    -------
    >>> cfg = {
    ...     "retriever": ["bm25", "dense"],
    ...     "top_k": [10, 100],
    ...     "embedder": {"name": "bge-small"},
    ... }
    >>> runs = expand_sweep(cfg)
    >>> len(runs)
    4
    """
    axes = _collect_axes(config)
    if not axes:
        return [copy.deepcopy(config)]

    paths = [a[0] for a in axes]
    value_lists = [a[1] for a in axes]
    combinations = list(itertools.product(*value_lists))

    runs: list[dict[str, Any]] = []
    for combo in combinations:
        run = copy.deepcopy(config)
        for path, val in zip(paths, combo):
            _set_path(run, path, val)
        runs.append(run)

    logger.info(
        "Sweep expanded",
        n_axes=len(axes),
        axes={p: len(v) for p, v in axes},
        n_runs=len(runs),
    )
    return runs


def describe_sweep(config: dict[str, Any]) -> dict[str, Any]:
    """Return a human-readable summary of the sweep without expanding."""
    axes = _collect_axes(config)
    n_runs = 1
    axis_info = {}
    for path, values in axes:
        axis_info[path] = values
        n_runs *= len(values)
    return {
        "n_axes": len(axes),
        "n_runs": n_runs if axes else 1,
        "axes": axis_info,
    }
