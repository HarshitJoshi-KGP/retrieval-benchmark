"""BEIR dataset loaders.

Supports loading from:
1. The official ``beir`` package (when installed and data is available).
2. A local directory in BEIR format (corpus.jsonl, queries.jsonl, qrels/*.tsv).
3. A built-in tiny synthetic dataset for offline unit tests.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from retrieval_benchmark.core.exceptions import DatasetError
from retrieval_benchmark.data.base import Document, IRDataset, Query, Qrels
from retrieval_benchmark.data.registry import register_dataset
from retrieval_benchmark.data.subsample import subsample_dataset
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)

# Default location for downloaded / cached BEIR data
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "retrieval-benchmark" / "beir"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _parse_qrels_row(row: list[str]) -> tuple[str, str, int] | None:
    """Parse one qrels row in either supported layout.

    - BEIR (3 columns):  query-id, corpus-id, score
    - TREC (4 columns):  query-id, iteration, doc-id, relevance
    """
    if len(row) == 3:
        qid, did, rel = row
    elif len(row) >= 4:
        qid, _, did, rel = row[:4]
    else:
        return None
    return qid, did, int(rel)


def _load_qrels_tsv(path: Path) -> Qrels:
    """Load qrels in BEIR 3-column or TREC 4-column format."""
    qrels: Qrels = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        first = next(reader, None)
        if first is None:
            return qrels
        rows = reader
        if first[0] not in ("query-id", "qid", "query_id"):
            # First row is data, not a header
            rows = iter([first, *reader])
        for row in rows:
            parsed = _parse_qrels_row(row)
            if parsed is None:
                continue
            qid, did, rel = parsed
            qrels.setdefault(qid, {})[did] = rel
    if not qrels:
        raise DatasetError(f"No qrels parsed from {path}; check the file format")
    return qrels


def load_beir_from_directory(
    data_dir: Path | str,
    *,
    name: str | None = None,
    split: str = "test",
) -> IRDataset:
    """Load a BEIR-formatted dataset from a local directory.

    Expected layout
    ---------------
    data_dir/
        corpus.jsonl
        queries.jsonl
        qrels/
            test.tsv   (or {split}.tsv)
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise DatasetError(f"BEIR data directory not found: {data_dir}")

    corpus_path = data_dir / "corpus.jsonl"
    queries_path = data_dir / "queries.jsonl"
    qrels_path = data_dir / "qrels" / f"{split}.tsv"

    if not corpus_path.exists():
        raise DatasetError(f"Missing corpus.jsonl in {data_dir}")
    if not queries_path.exists():
        raise DatasetError(f"Missing queries.jsonl in {data_dir}")
    if not qrels_path.exists():
        # try alternative names
        alt = data_dir / "qrels" / f"{split}.txt"
        if alt.exists():
            qrels_path = alt
        else:
            raise DatasetError(f"Missing qrels for split '{split}' in {data_dir}")

    raw_corpus = _load_jsonl(corpus_path)
    raw_queries = _load_jsonl(queries_path)
    qrels = _load_qrels_tsv(qrels_path)

    corpus = [
        Document(
            doc_id=str(row.get("_id", row.get("id"))),
            text=str(row.get("text", "")),
            title=row.get("title"),
            metadata={k: v for k, v in row.items() if k not in ("_id", "id", "text", "title")},
        )
        for row in raw_corpus
    ]
    queries = [
        Query(
            query_id=str(row.get("_id", row.get("id"))),
            text=str(row.get("text", "")),
            metadata={k: v for k, v in row.items() if k not in ("_id", "id", "text")},
        )
        for row in raw_queries
    ]

    # Keep only queries that have qrels
    qrels_qids = set(qrels.keys())
    queries = [q for q in queries if q.query_id in qrels_qids]

    ds_name = name or data_dir.name
    return IRDataset(
        name=ds_name,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        metadata={"source": "beir_local", "path": str(data_dir), "split": split},
    )


def load_beir_with_package(
    dataset_name: str,
    *,
    split: str = "test",
    cache_dir: Path | str | None = None,
) -> IRDataset:
    """Load a BEIR dataset using the official ``beir`` package.

    Downloads data on first use into ``cache_dir``.
    """
    try:
        from beir import util as beir_util
        from beir.datasets.data_loader import GenericDataLoader
    except ImportError as exc:
        raise DatasetError(
            "The 'beir' package is required to download datasets automatically. "
            "Install it with: pip install beir   "
            "Or place a local BEIR-formatted directory and use load_beir_from_directory()."
        ) from exc

    cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)

    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset_name}.zip"
    data_path = beir_util.download_and_unzip(url, str(cache_dir))

    corpus_dict, queries_dict, qrels = GenericDataLoader(data_folder=data_path).load(split=split)

    corpus = [
        Document(
            doc_id=did,
            text=body.get("text", ""),
            title=body.get("title"),
        )
        for did, body in corpus_dict.items()
    ]
    queries = [
        Query(query_id=qid, text=text) for qid, text in queries_dict.items()
    ]

    return IRDataset(
        name=dataset_name,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        metadata={"source": "beir_package", "path": data_path, "split": split},
    )


# ---------------------------------------------------------------------------
# Synthetic dataset (always available, no download)
# ---------------------------------------------------------------------------

def _build_synthetic_scifact(n_docs: int = 200, n_queries: int = 20) -> IRDataset:
    """Tiny deterministic synthetic dataset shaped like SciFact for unit tests."""
    corpus = [
        Document(
            doc_id=f"d{i}",
            title=f"Paper {i}",
            text=f"This is the abstract of scientific paper number {i} about topic {i % 10}.",
        )
        for i in range(n_docs)
    ]
    queries = [
        Query(query_id=f"q{i}", text=f"What is the finding about topic {i % 10}?")
        for i in range(n_queries)
    ]
    # Each query is relevant to a few docs sharing the same topic bucket
    qrels: Qrels = {}
    for i, q in enumerate(queries):
        topic = i % 10
        relevant = [f"d{j}" for j in range(n_docs) if j % 10 == topic][:3]
        qrels[q.query_id] = {did: 1 for did in relevant}

    return IRDataset(
        name="synthetic-scifact",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        metadata={"source": "synthetic", "n_docs": n_docs, "n_queries": n_queries},
    )


# ---------------------------------------------------------------------------
# Registered loaders
# ---------------------------------------------------------------------------

def _make_beir_loader(dataset_name: str):
    """Factory that returns a registered loader for a named BEIR dataset."""

    def loader(
        *,
        split: str = "test",
        cache_dir: str | Path | None = None,
        corpus_size: int | None = None,
        seed: int = 42,
        local_path: str | Path | None = None,
        **_kwargs: Any,
    ) -> IRDataset:
        if local_path is not None:
            ds = load_beir_from_directory(local_path, name=dataset_name, split=split)
        else:
            try:
                ds = load_beir_with_package(
                    dataset_name, split=split, cache_dir=cache_dir
                )
            except DatasetError:
                # Fall back to synthetic for offline / CI environments
                logger.warning(
                    "BEIR package or network unavailable; using synthetic data",
                    dataset=dataset_name,
                )
                ds = _build_synthetic_scifact()
                ds = IRDataset(
                    name=dataset_name,
                    corpus=ds.corpus,
                    queries=ds.queries,
                    qrels=ds.qrels,
                    metadata={**ds.metadata, "fallback": "synthetic"},
                )

        if corpus_size is not None:
            ds = subsample_dataset(ds, corpus_size, seed=seed)
        return ds

    return loader


# Register standard BEIR datasets used in this project
for _name in (
    "scifact",
    "fiqa",
    "nfcorpus",
    "trec-covid",
    "nq",
    "msmarco",
    "quora",
    "arguana",
    "webis-touche2020",
    "scidocs",
    "climate-fever",
    "dbpedia-entity",
    "fever",
    "hotpotqa",
):
    register_dataset(_name)(_make_beir_loader(_name))


@register_dataset("synthetic-scifact")
def load_synthetic_scifact(
    *,
    n_docs: int = 200,
    n_queries: int = 20,
    corpus_size: int | None = None,
    seed: int = 42,
    **_kwargs: Any,
) -> IRDataset:
    """Always-available synthetic dataset for tests and offline development."""
    ds = _build_synthetic_scifact(n_docs=n_docs, n_queries=n_queries)
    if corpus_size is not None:
        ds = subsample_dataset(ds, corpus_size, seed=seed)
    return ds
