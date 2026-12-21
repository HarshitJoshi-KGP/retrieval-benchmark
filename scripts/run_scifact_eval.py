"""Real-data evaluation: BM25 vs dense vs hybrid (RRF) on BEIR SciFact.

Uses this repo's own retrievers, nDCG implementation and statistics module
(bootstrap CIs, paired t-test, Wilcoxon signed-rank), so the numbers it
writes are reproducible from the code in this repository.

Usage
-----
    # 1. Get the data (BEIR format)
    curl -O https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
    unzip scifact.zip -d data/

    # 2. Install the dense extras (CPU wheels keep the download small)
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[dense,analysis]"

    # 3. Run
    python scripts/run_scifact_eval.py --data-dir data/scifact \
        --embedder all-MiniLM-L6-v2 --output examples/scifact_report

Writes per_query.csv (one row per query per method), summary.json and
summary.md into --output.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import time
from pathlib import Path

from retrieval_benchmark.analysis.statistics import (
    bootstrap_ci,
    paired_ttest,
    wilcoxon_signed_rank,
)
from retrieval_benchmark.data.beir import load_beir_from_directory
from retrieval_benchmark.evaluation.metrics.ndcg import NDCGAtK
from retrieval_benchmark.evaluation.metrics.recall import RecallAtK
from retrieval_benchmark.retrievers.dense.dense_retriever import DenseRetriever
from retrieval_benchmark.retrievers.hybrid.hybrid_retriever import HybridRetriever
from retrieval_benchmark.retrievers.sparse.bm25 import BM25Retriever
from retrieval_benchmark.utils.seed import set_global_seed

N_BOOTSTRAP = 1000
SEED = 42


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--embedder", default="all-MiniLM-L6-v2")
    ap.add_argument("--index", default="faiss_flat")
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--candidate-k", type=int, default=100)
    ap.add_argument("--output", default="examples/scifact_report")
    args = ap.parse_args()

    set_global_seed(SEED)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    ds = load_beir_from_directory(args.data_dir, name="scifact", split="test")
    print(f"Loaded {ds.name}: {len(ds.corpus)} docs, {len(ds.queries)} test queries")

    bm25 = BM25Retriever()
    dense = DenseRetriever(embedder=args.embedder, index=args.index)
    hybrid = HybridRetriever(
        sparse=bm25,
        dense=dense,
        fusion="rrf",
        fusion_kwargs={"k": args.rrf_k},
        candidate_k=args.candidate_k,
    )

    t0 = time.perf_counter()
    hybrid.index(ds.corpus)  # indexes BM25 and dense once; reused below
    index_s = time.perf_counter() - t0
    print(f"Indexed in {index_s:.1f}s (dense embedding {dense.embedding_time_s:.1f}s)")

    methods = {"BM25": bm25, f"Dense ({args.embedder})": dense, "Hybrid (RRF)": hybrid}
    metrics = [NDCGAtK(10), RecallAtK(100)]

    per_query: dict[str, dict[str, dict[str, float]]] = {}
    timing: dict[str, float] = {}
    for name, retr in methods.items():
        t = time.perf_counter()
        results = retr.search(ds.queries, top_k=100)
        timing[name] = (time.perf_counter() - t) * 1000 / len(ds.queries)
        per_query[name] = {}
        for m in metrics:
            per_query[name][m.name] = m.compute(results, ds.qrels).per_query
        print(f"{name}: searched in {timing[name]:.2f} ms/query")

    qids = sorted(per_query["BM25"]["ndcg@10"].keys())
    names = list(methods)

    summary: dict = {
        "dataset": "BEIR SciFact (test split)",
        "n_docs": len(ds.corpus),
        "n_queries": len(qids),
        "embedder": args.embedder,
        "index": args.index,
        "rrf_k": args.rrf_k,
        "candidate_k": args.candidate_k,
        "bootstrap": {"n": N_BOOTSTRAP, "level": 0.95, "seed": SEED},
        "git_sha": git_sha(),
        "platform": platform.platform(),
        "methods": {},
        "comparisons": {},
    }
    for name in names:
        summary["methods"][name] = {"avg_search_ms_per_query": round(timing[name], 3)}
        for metric in per_query[name]:
            vals = [per_query[name][metric][q] for q in qids]
            ci = bootstrap_ci(vals, n_bootstrap=N_BOOTSTRAP, seed=SEED)
            summary["methods"][name][metric] = {
                "mean": round(ci.mean, 4),
                "ci95": [round(ci.lower, 4), round(ci.upper, 4)],
            }

    # Paired tests on per-query nDCG@10: hybrid vs each single method, dense vs BM25
    pairs = [(names[2], names[0]), (names[2], names[1]), (names[1], names[0])]
    for a, b in pairs:
        x = [per_query[a]["ndcg@10"][q] for q in qids]
        y = [per_query[b]["ndcg@10"][q] for q in qids]
        diffs = [xi - yi for xi, yi in zip(x, y)]
        dci = bootstrap_ci(diffs, n_bootstrap=N_BOOTSTRAP, seed=SEED)
        t = paired_ttest(x, y)
        w = wilcoxon_signed_rank(x, y)
        summary["comparisons"][f"{a} vs {b}"] = {
            "ndcg@10_diff": round(dci.mean, 4),
            "diff_ci95": [round(dci.lower, 4), round(dci.upper, 4)],
            "paired_t_p": float(f"{t.p_value:.3g}"),
            "wilcoxon_p": float(f"{w.p_value:.3g}"),
            "queries_better": sum(d > 0 for d in diffs),
            "queries_worse": sum(d < 0 for d in diffs),
            "queries_tied": sum(d == 0 for d in diffs),
        }

    with open(out / "per_query.csv", "w", newline="") as f:
        wr = csv.writer(f)
        metric_names = list(per_query[names[0]])
        wr.writerow(["query_id", "method", *metric_names])
        for name in names:
            for q in qids:
                wr.writerow([q, name, *(round(per_query[name][m][q], 6) for m in metric_names)])

    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    lines = [
        f"# SciFact results ({summary['n_queries']} test queries, {summary['n_docs']} docs)",
        "",
        f"Embedder `{args.embedder}`, index `{args.index}`, RRF k={args.rrf_k}, "
        f"candidates={args.candidate_k}. 95% CIs: percentile bootstrap, {N_BOOTSTRAP} resamples.",
        "",
        "| Method | nDCG@10 [95% CI] | Recall@100 [95% CI] | Search ms/query |",
        "|---|---|---|---|",
    ]
    for name in names:
        m = summary["methods"][name]
        n10 = m["ndcg@10"]
        r100 = m.get("recall@100")
        r100s = f"{r100['mean']:.3f} [{r100['ci95'][0]:.3f}, {r100['ci95'][1]:.3f}]" if r100 else "n/a"
        lines.append(
            f"| {name} | {n10['mean']:.3f} [{n10['ci95'][0]:.3f}, {n10['ci95'][1]:.3f}] | "
            f"{r100s} | {m['avg_search_ms_per_query']:.2f} |"
        )
    lines += ["", "| Comparison (nDCG@10) | Diff [95% CI] | Paired t p | Wilcoxon p | Better / worse / tied |",
              "|---|---|---|---|---|"]
    for k, c in summary["comparisons"].items():
        lines.append(
            f"| {k} | {c['ndcg@10_diff']:+.3f} [{c['diff_ci95'][0]:+.3f}, {c['diff_ci95'][1]:+.3f}] | "
            f"{c['paired_t_p']:.3g} | {c['wilcoxon_p']:.3g} | "
            f"{c['queries_better']} / {c['queries_worse']} / {c['queries_tied']} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
