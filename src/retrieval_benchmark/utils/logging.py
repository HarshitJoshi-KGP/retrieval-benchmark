"""Structured logging configuration using structlog.

Provides JSON-capable logs with experiment context binding.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog


def configure_logging(
    level: str = "INFO",
    json_logs: bool = False,
    experiment_id: str | None = None,
) -> None:
    """Configure structlog + stdlib logging.

    Parameters
    ----------
    level:
        Root log level (DEBUG, INFO, WARNING, ERROR).
    json_logs:
        If True, emit JSON lines (recommended for long-running benchmarks).
    experiment_id:
        Optional experiment ID bound into every log record.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if json_logs:
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())

    structlog.configure(
        processors=shared_processors
        + [
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(log_level)

    # Quiet noisy libraries
    for name in ("urllib3", "filelock", "huggingface_hub", "transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)

    if experiment_id:
        structlog.contextvars.bind_contextvars(experiment_id=experiment_id)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a structlog logger (optionally named)."""
    return structlog.get_logger(name)


def bind_experiment(experiment_id: str, **kwargs: Any) -> None:
    """Bind experiment-level context that will appear on all subsequent logs."""
    structlog.contextvars.bind_contextvars(experiment_id=experiment_id, **kwargs)


def clear_context() -> None:
    """Clear all bound context variables."""
    structlog.contextvars.clear_contextvars()
