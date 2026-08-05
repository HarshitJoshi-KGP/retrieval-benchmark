#!/usr/bin/env python3
"""End-to-end benchmark runner with reporting.

Example
-------
python scripts/run_benchmark.py \\
    --dataset synthetic-scifact \\
    --retrievers bm25 dense hybrid \\
    --corpus-sizes 50 100 \\
    --top-k 10 \\
    --output results/demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src is on path when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retrieval_benchmark.data import get_dataset
from retrieval_benchmark.evaluation import compute_system_metrics, evaluate
from retrieval_benchmark.experiments.tracker import ExperimentTracker
from retrieval_benchmark.reporting.export import export_metrics_csv, export_result_json
from retrieval_benchmark.reporting.markdown import generate_markdown_report
from retrieval_benchmark.reporting.plots import Plotter
from retrieval_benchmark.retrievers import get_retriever
from retrieval_benchmark.core.result import RetrievalResult
from retrieval_benchmark.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


def build_retriever(name: str, embedder: str, index: str, fusion: str):
    if name == "dense":
        return get_retriever("dense", embedder=embedder, index=index)
    if name == "hybrid":
        return get_retriever(
            "hybrid",
            fusion=fusion,
            dense_kwargs={"embedder": embedder, "index": index},
        )
    return get_retriever(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval benchmark")
    parser.add_argument("--dataset", default="synthetic-scifact")
    parser.add_argument("--retrievers", nargs="+", default=["bm25", "dense", "hybrid"])
    parser.add_argument("--corpus-sizes", nargs="+", type=int, default=[50, 100])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--embedder", default="mock-384")
    parser.add_argument("--index", default="numpy_flat")
    parser.add_argument("--fusion", default="rrf")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["recall@10", "mrr", "ndcg@10", "map", "precision@10", "hit_rate@10"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="artifacts/reports/latest")
    args = parser.parse_args()

    configure_logging(level="INFO")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    config = vars(args)
    tracker = ExperimentTracker(config, seed=args.seed, artifacts_root="artifacts")
    tracker.start()

    retrieval_results: list[RetrievalResult] = []

    for corpus_size in args.corpus_sizes:
        ds = get_dataset(args.dataset, corpus_size=corpus_size, seed=args.seed)
        for ret_name in args.retrievers:
            logger.info(
                "Running",
                retriever=ret_name,
                corpus_size=ds.corpus_size,
            )
            retriever = build_retriever(ret_name, args.embedder, args.index, args.fusion)
            import time

            t0 = time.perf_counter()
            retriever.index(ds.corpus)
            build_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            qresults = retriever.search(ds.queries, top_k=args.top_k)
            search_time = time.perf_counter() - t1

            metrics = evaluate(qresults, ds.qrels, metric_names=args.metrics)
            emb_time = getattr(retriever, "embedding_time_s", None)
            idx_bytes = getattr(retriever, "index_size_bytes", None)
            sys_m = compute_system_metrics(
                qresults,
                total_time_s=search_time,
                index_build_time_s=build_time,
                embedding_time_s=emb_time,
                index_size_mb=(idx_bytes / (1024 * 1024)) if idx_bytes else None,
            )
            rr = RetrievalResult(
                retriever_name=getattr(retriever, "name", ret_name),
                dataset_name=ds.name,
                corpus_size=ds.corpus_size,
                top_k=args.top_k,
                query_results=tuple(qresults),
                metrics=tuple(metrics),
                system=sys_m,
            )
            retrieval_results.append(rr)

    exp = tracker.finish(retrieval_results=retrieval_results)

    export_metrics_csv(exp, output / "metrics.csv")
    export_result_json(exp, output / "result.json")
    plotter = Plotter(retrieval_results, output_dir=output / "figures")
    plot_paths = plotter.generate_all(k=args.top_k)
    generate_markdown_report(
        exp,
        output / "report.md",
        title="Retrieval Benchmark Report",
        plot_paths=plot_paths,
    )
    logger.info("Benchmark complete", output=str(output), experiment_id=exp.experiment_id)


if __name__ == "__main__":
    main()
