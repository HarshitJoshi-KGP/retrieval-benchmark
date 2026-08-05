"""Command-line interface (Typer)."""

from __future__ import annotations

import typer

from retrieval_benchmark import __version__
from retrieval_benchmark.utils.logging import configure_logging, get_logger

app = typer.Typer(
    name="retrieval-benchmark",
    help="Retrieval System Benchmarking & Scaling Study",
    add_completion=False,
)
logger = get_logger(__name__)


@app.command()
def version() -> None:
    """Print package version."""
    typer.echo(__version__)


@app.command()
def info() -> None:
    """Print environment / hardware summary."""
    from retrieval_benchmark.utils.hardware import collect_hardware_info

    configure_logging(level="INFO")
    hw = collect_hardware_info()
    for k, v in hw.to_dict().items():
        typer.echo(f"{k}: {v}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    reload: bool = typer.Option(False, help="Auto-reload on code changes"),
) -> None:
    """Start the FastAPI server."""
    try:
        import uvicorn
    except ImportError as exc:
        typer.echo("uvicorn is required: pip install 'retrieval-benchmark[api]'", err=True)
        raise typer.Exit(1) from exc

    configure_logging(level="INFO")
    typer.echo(f"Starting API on http://{host}:{port}")
    uvicorn.run(
        "retrieval_benchmark.api.app:app",
        host=host,
        port=port,
        reload=reload,
    )


@app.callback()
def main(
    log_level: str = typer.Option("INFO", help="Logging level"),
    json_logs: bool = typer.Option(False, help="Emit JSON logs"),
) -> None:
    """Retrieval Benchmark CLI."""
    configure_logging(level=log_level, json_logs=json_logs)


if __name__ == "__main__":
    app()
