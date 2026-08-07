"""Publication-quality plots for the scaling study."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from retrieval_benchmark.core.result import RetrievalResult
from retrieval_benchmark.reporting.export import retrieval_results_to_records
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)

# Prefer non-interactive backend
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class Plotter:
    """Generate standard scaling-study figures from RetrievalResults."""

    def __init__(
        self,
        results: Sequence[RetrievalResult],
        *,
        output_dir: str | Path = "artifacts/reports",
        dpi: int = 150,
        style: str = "seaborn-v0_8-whitegrid",
    ) -> None:
        self.records = retrieval_results_to_records(results)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        try:
            plt.style.use(style)
        except OSError:
            pass  # style not available

    def _group(self, metric: str) -> dict[str, tuple[list[float], list[float]]]:
        """Group (corpus_size, metric_value) by retriever name."""
        groups: dict[str, list[tuple[float, float]]] = {}
        for r in self.records:
            if metric not in r or r[metric] is None:
                continue
            key = r["retriever"]
            groups.setdefault(key, []).append((r["corpus_size"], r[metric]))
        out: dict[str, tuple[list[float], list[float]]] = {}
        for key, pairs in groups.items():
            pairs.sort(key=lambda x: x[0])
            xs = [p[0] for p in pairs]
            ys = [p[1] for p in pairs]
            out[key] = (xs, ys)
        return out

    def _line_plot(
        self,
        metric: str,
        ylabel: str,
        title: str,
        filename: str,
        *,
        log_x: bool = True,
        log_y: bool = False,
    ) -> Path:
        groups = self._group(metric)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, (xs, ys) in sorted(groups.items()):
            ax.plot(xs, ys, marker="o", label=name)
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("Corpus size")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, frameon=True)
        ax.grid(True, which="both", ls="--", alpha=0.4)
        fig.tight_layout()
        out = self.output_dir / filename
        fig.savefig(out, dpi=self.dpi)
        plt.close(fig)
        logger.info("Saved plot", path=str(out))
        return out

    def plot_recall_vs_corpus_size(self, k: int = 10) -> Path:
        return self._line_plot(
            f"recall@{k}",
            f"Recall@{k}",
            f"Recall@{k} vs Corpus Size",
            f"recall{k}_vs_corpus_size.png",
        )

    def plot_mrr_vs_corpus_size(self) -> Path:
        return self._line_plot(
            "mrr",
            "MRR",
            "MRR vs Corpus Size",
            "mrr_vs_corpus_size.png",
        )

    def plot_latency_vs_corpus_size(self) -> Path:
        return self._line_plot(
            "latency_p50_ms",
            "P50 Latency (ms)",
            "Latency vs Corpus Size",
            "latency_vs_corpus_size.png",
            log_y=True,
        )

    def plot_throughput_vs_corpus_size(self) -> Path:
        return self._line_plot(
            "qps",
            "Queries / second",
            "Throughput vs Corpus Size",
            "throughput_vs_corpus_size.png",
        )

    def plot_memory_vs_corpus_size(self) -> Path:
        return self._line_plot(
            "peak_memory_mb",
            "Peak Memory (MB)",
            "Memory vs Corpus Size",
            "memory_vs_corpus_size.png",
        )

    def plot_index_build_time(self) -> Path:
        return self._line_plot(
            "index_build_time_s",
            "Index Build Time (s)",
            "Index Build Time vs Corpus Size",
            "index_build_time.png",
            log_y=True,
        )

    def plot_recall_vs_latency(self, k: int = 10) -> Path:
        """Scatter: latency (x) vs recall (y), one point per run."""
        metric = f"recall@{k}"
        fig, ax = plt.subplots(figsize=(7, 4.5))
        by_retriever: dict[str, list[tuple[float, float]]] = {}
        for r in self.records:
            if metric not in r or r.get("latency_p50_ms") is None:
                continue
            by_retriever.setdefault(r["retriever"], []).append(
                (r["latency_p50_ms"], r[metric])
            )
        for name, pts in sorted(by_retriever.items()):
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.scatter(xs, ys, label=name, s=40, alpha=0.8)
        ax.set_xlabel("P50 Latency (ms)")
        ax.set_ylabel(f"Recall@{k}")
        ax.set_title(f"Recall@{k} vs Latency")
        ax.legend(fontsize=8)
        ax.grid(True, ls="--", alpha=0.4)
        fig.tight_layout()
        out = self.output_dir / f"recall{k}_vs_latency.png"
        fig.savefig(out, dpi=self.dpi)
        plt.close(fig)
        logger.info("Saved plot", path=str(out))
        return out

    def plot_hybrid_gain(self, metric: str = "recall@10") -> Path | None:
        """Bar chart: hybrid minus best single-method score, per corpus size."""
        # Collect by (corpus_size, retriever)
        table: dict[int, dict[str, float]] = {}
        for r in self.records:
            if metric not in r:
                continue
            table.setdefault(r["corpus_size"], {})[r["retriever"]] = r[metric]

        sizes = sorted(table.keys())
        gains = []
        labels = []
        for size in sizes:
            methods = table[size]
            hybrid_keys = [k for k in methods if k.startswith("hybrid")]
            single = {k: v for k, v in methods.items() if not k.startswith("hybrid")}
            if not hybrid_keys or not single:
                continue
            best_single = max(single.values())
            best_hybrid = max(methods[k] for k in hybrid_keys)
            gains.append(best_hybrid - best_single)
            labels.append(str(size))

        if not gains:
            logger.warning("No hybrid gain data to plot")
            return None

        fig, ax = plt.subplots(figsize=(7, 4.5))
        colors = ["#2ecc71" if g >= 0 else "#e74c3c" for g in gains]
        ax.bar(labels, gains, color=colors)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("Corpus size")
        ax.set_ylabel(f"Hybrid gain ({metric})")
        ax.set_title(f"Hybrid Gain over Best Single Method ({metric})")
        ax.grid(True, axis="y", ls="--", alpha=0.4)
        fig.tight_layout()
        out = self.output_dir / "hybrid_gain.png"
        fig.savefig(out, dpi=self.dpi)
        plt.close(fig)
        logger.info("Saved plot", path=str(out))
        return out

    def generate_all(self, k: int = 10) -> list[Path]:
        """Generate the full standard plot suite."""
        paths: list[Path] = []
        for fn in (
            lambda: self.plot_recall_vs_corpus_size(k),
            self.plot_mrr_vs_corpus_size,
            self.plot_latency_vs_corpus_size,
            self.plot_throughput_vs_corpus_size,
            self.plot_memory_vs_corpus_size,
            self.plot_index_build_time,
            lambda: self.plot_recall_vs_latency(k),
            lambda: self.plot_hybrid_gain(f"recall@{k}"),
        ):
            try:
                p = fn()
                if p is not None:
                    paths.append(p)
            except Exception as exc:
                logger.warning("Plot generation failed", error=str(exc))
        return paths
