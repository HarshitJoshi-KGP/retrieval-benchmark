#!/usr/bin/env python3
"""Interactive Streamlit dashboard for the retrieval-benchmark package.

Runs entirely offline using the synthetic-scifact dataset and mock embedder
(no downloads, no GPU, no external services) -- so it works out of the box
on Streamlit Community Cloud. Real BEIR datasets and real embedders can be
selected too, but those require the optional [dense] extras and, for BEIR
datasets, a one-time download the first time they're used.

Run locally:
    pip install -e ".[dev]"
    pip install streamlit
    streamlit run app_streamlit.py

Deploy on Streamlit Community Cloud:
    Point the app at this file (app_streamlit.py) in a repo that also has
    requirements.txt at the root -- see that file for the pinned deps.
"""

from __future__ import annotations

# Add src/ to path for Streamlit Cloud compatibility
import sys
from pathlib import Path

_pkg_root = Path(__file__).resolve().parent
_src_path = _pkg_root / "src"
if str(_src_path) not in sys.path and _src_path.exists():
    sys.path.insert(0, str(_src_path))

import time

import pandas as pd
import streamlit as st

from retrieval_benchmark.core.result import RetrievalResult
from retrieval_benchmark.data import get_dataset
from retrieval_benchmark.data.registry import dataset_registry
from retrieval_benchmark.evaluation import compute_system_metrics, evaluate
from retrieval_benchmark.reporting.export import retrieval_results_to_records
from retrieval_benchmark.retrievers import get_retriever

st.set_page_config(
    page_title="Retrieval Benchmark",
    page_icon="\U0001f50d",
    layout="wide",
)

OFFLINE_SAFE_DATASETS = ["synthetic-scifact"]
DEFAULT_METRICS = ["recall@10", "mrr", "ndcg@10", "map", "precision@10", "hit_rate@10"]


def build_retriever(name: str, embedder: str, index: str, fusion: str):
    """Same retriever-construction logic as scripts/run_benchmark.py."""
    if name == "dense":
        return get_retriever("dense", embedder=embedder, index=index)
    if name == "hybrid":
        return get_retriever(
            "hybrid",
            fusion=fusion,
            dense_kwargs={"embedder": embedder, "index": index},
        )
    return get_retriever(name)


@st.cache_data(show_spinner=False)
def run_benchmark(
    dataset_name: str,
    retriever_names: tuple[str, ...],
    corpus_sizes: tuple[int, ...],
    top_k: int,
    embedder: str,
    index: str,
    fusion: str,
    metric_names: tuple[str, ...],
    seed: int,
) -> list[dict]:
    """Run the benchmark and return flattened records ready for a DataFrame.

    Cached on its arguments, so re-running with the same settings is instant
    and changing one slider only re-runs what's needed.
    """
    results: list[RetrievalResult] = []

    for corpus_size in corpus_sizes:
        ds = get_dataset(dataset_name, corpus_size=corpus_size, seed=seed)
        for ret_name in retriever_names:
            retriever = build_retriever(ret_name, embedder, index, fusion)

            t0 = time.perf_counter()
            retriever.index(ds.corpus)
            build_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            query_results = retriever.search(ds.queries, top_k=top_k)
            search_time = time.perf_counter() - t1

            metrics = evaluate(query_results, ds.qrels, metric_names=list(metric_names))
            emb_time = getattr(retriever, "embedding_time_s", None)
            idx_bytes = getattr(retriever, "index_size_bytes", None)
            sys_m = compute_system_metrics(
                query_results,
                total_time_s=search_time,
                index_build_time_s=build_time,
                embedding_time_s=emb_time,
                index_size_mb=(idx_bytes / (1024 * 1024)) if idx_bytes else None,
            )
            results.append(
                RetrievalResult(
                    retriever_name=getattr(retriever, "name", ret_name),
                    dataset_name=ds.name,
                    corpus_size=ds.corpus_size,
                    top_k=top_k,
                    query_results=tuple(query_results),
                    metrics=tuple(metrics),
                    system=sys_m,
                )
            )

    return retrieval_results_to_records(results)


def main() -> None:
    st.title("\U0001f50d Retrieval Benchmark Dashboard")
    st.caption(
        "Sparse (BM25), dense, and hybrid retrieval compared across corpus sizes -- "
        "runs fully offline via a mock embedder and synthetic dataset."
    )

    with st.sidebar:
        st.header("Configuration")

        available_datasets = [
            d for d in dataset_registry.keys() if d in OFFLINE_SAFE_DATASETS
        ] or OFFLINE_SAFE_DATASETS
        dataset_name = st.selectbox("Dataset", available_datasets, index=0)
        st.caption(
            "Only the offline synthetic dataset is exposed here so the app works "
            "without downloads. The full BEIR dataset list is available when "
            "running the CLI locally."
        )

        retriever_names = st.multiselect(
            "Retrievers",
            options=["bm25", "dense", "hybrid"],
            default=["bm25", "dense", "hybrid"],
        )

        corpus_sizes = st.multiselect(
            "Corpus sizes",
            options=[25, 50, 100, 150, 200],
            default=[50, 100],
        )

        top_k = st.slider("top_k", min_value=1, max_value=20, value=10)

        with st.expander("Advanced"):
            embedder = st.selectbox("Embedder", ["mock-384"], index=0)
            index_backend = st.selectbox("Index backend", ["numpy_flat"], index=0)
            fusion = st.selectbox("Hybrid fusion method", ["rrf"], index=0)
            metric_names = st.multiselect(
                "Metrics", options=DEFAULT_METRICS, default=DEFAULT_METRICS
            )
            seed = st.number_input("Seed", min_value=0, value=42, step=1)

        run_clicked = st.button("Run benchmark", type="primary", use_container_width=True)

    if not retriever_names or not corpus_sizes:
        st.info("Pick at least one retriever and one corpus size in the sidebar, then run.")
        return

    if not run_clicked and "records" not in st.session_state:
        real_run = Path(__file__).resolve().parent / "examples" / "scifact_report" / "summary.md"
        if real_run.exists():
            st.subheader("Saved run on real data")
            st.markdown(real_run.read_text(encoding="utf-8").replace("# SciFact results", "BEIR SciFact", 1))
            st.subheader("Try the pipeline")
            st.caption("Live runs here use a small synthetic corpus and random embeddings, so dense scores are meaningless.")
        st.info("Configure the run in the sidebar and click **Run benchmark**.")
        return

    if run_clicked:
        with st.spinner("Running benchmark..."):
            st.session_state["records"] = run_benchmark(
                dataset_name,
                tuple(retriever_names),
                tuple(sorted(corpus_sizes)),
                top_k,
                embedder,
                index_backend,
                fusion,
                tuple(metric_names),
                seed,
            )

    records = st.session_state.get("records", [])
    if not records:
        st.warning("No results produced -- check your configuration.")
        return

    df = pd.DataFrame(records)

    st.subheader("Metrics table")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download metrics.csv",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="metrics.csv",
        mime="text/csv",
    )

    st.subheader("Quality vs. corpus size")
    quality_metric = st.selectbox(
        "Metric to plot", options=[m for m in metric_names if m in df.columns]
    )
    if quality_metric:
        pivot = df.pivot_table(
            index="corpus_size", columns="retriever", values=quality_metric
        )
        st.line_chart(pivot)

    st.subheader("System metrics vs. corpus size")
    col1, col2 = st.columns(2)
    with col1:
        st.caption("P50 latency (ms)")
        st.line_chart(df.pivot_table(index="corpus_size", columns="retriever", values="latency_p50_ms"))
    with col2:
        st.caption("Throughput (QPS)")
        st.line_chart(df.pivot_table(index="corpus_size", columns="retriever", values="qps"))

    st.subheader("Try a live search")
    search_col1, search_col2 = st.columns([3, 1])
    with search_col1:
        query_text = st.text_input("Query text", value="What is the effect of statins?")
    with search_col2:
        search_retriever = st.selectbox("Retriever", options=retriever_names, key="search_retriever")
    search_corpus_size = st.select_slider("Corpus size for this search", options=sorted(corpus_sizes))

    if st.button("Search"):
        ds = get_dataset(dataset_name, corpus_size=search_corpus_size, seed=seed)
        retriever = build_retriever(search_retriever, embedder, index_backend, fusion)
        retriever.index(ds.corpus)
        from retrieval_benchmark.data.base import Query

        q = Query(query_id="ui_query", text=query_text)
        result = retriever.search([q], top_k=top_k)[0]
        rows = [
            {"rank": rd.rank, "score": rd.score, "doc_id": rd.doc_id, "text": rd.text}
            for rd in result.ranked_docs
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
