"""Corpus subsampling with reproducibility guarantees.

When a target corpus size is smaller than the full corpus, we:
1. Keep all documents that appear in qrels (so evaluation remains meaningful).
2. Fill the remaining budget with a seeded random sample of non-relevant docs.
3. Drop queries that end up with zero remaining relevant documents.
"""

from __future__ import annotations

import random

from retrieval_benchmark.data.base import Document, IRDataset, Qrels
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


def subsample_dataset(
    dataset: IRDataset,
    corpus_size: int,
    *,
    seed: int = 42,
    min_relevants_per_query: int = 1,
) -> IRDataset:
    """Return a new IRDataset whose corpus has at most ``corpus_size`` documents.

    Parameters
    ----------
    dataset:
        Source dataset.
    corpus_size:
        Desired maximum number of documents. If >= full size, returns a shallow
        copy with updated metadata.
    seed:
        RNG seed for the random fill of non-qrel documents.
    min_relevants_per_query:
        Queries with fewer than this many relevant docs in the subsampled
        corpus are dropped.
    """
    if corpus_size >= dataset.corpus_size:
        logger.info(
            "No subsampling needed",
            requested=corpus_size,
            actual=dataset.corpus_size,
        )
        return IRDataset(
            name=dataset.name,
            corpus=list(dataset.corpus),
            queries=list(dataset.queries),
            qrels=dict(dataset.qrels),
            metadata={
                **dataset.metadata,
                "subsampled": False,
                "requested_corpus_size": corpus_size,
            },
        )

    if corpus_size < 1:
        raise ValueError(f"corpus_size must be >= 1, got {corpus_size}")

    # Collect all doc_ids that are relevant for at least one query
    relevant_doc_ids: set[str] = set()
    for doc_grades in dataset.qrels.values():
        relevant_doc_ids.update(doc_grades.keys())

    doc_by_id = {d.doc_id: d for d in dataset.corpus}
    # Only keep relevant docs that actually exist in the corpus
    kept_relevant = [doc_by_id[did] for did in relevant_doc_ids if did in doc_by_id]

    if len(kept_relevant) > corpus_size:
        # Extreme case: more relevant docs than budget. Sample relevants.
        rng = random.Random(seed)
        kept_relevant = rng.sample(kept_relevant, corpus_size)
        non_relevant: list[Document] = []
    else:
        budget = corpus_size - len(kept_relevant)
        non_rel_ids = [
            d.doc_id for d in dataset.corpus if d.doc_id not in relevant_doc_ids
        ]
        rng = random.Random(seed)
        sampled_ids = rng.sample(non_rel_ids, min(budget, len(non_rel_ids)))
        non_relevant = [doc_by_id[did] for did in sampled_ids]

    new_corpus = kept_relevant + non_relevant
    new_corpus_ids = {d.doc_id for d in new_corpus}

    # Filter qrels and queries
    new_qrels: Qrels = {}
    kept_query_ids: set[str] = set()
    for qid, grades in dataset.qrels.items():
        filtered = {did: g for did, g in grades.items() if did in new_corpus_ids}
        if len(filtered) >= min_relevants_per_query:
            new_qrels[qid] = filtered
            kept_query_ids.add(qid)

    new_queries = [q for q in dataset.queries if q.query_id in kept_query_ids]

    logger.info(
        "Corpus subsampled",
        original_size=dataset.corpus_size,
        new_size=len(new_corpus),
        relevant_kept=len(kept_relevant),
        non_relevant_added=len(non_relevant),
        queries_kept=len(new_queries),
        queries_dropped=dataset.num_queries - len(new_queries),
        seed=seed,
    )

    return IRDataset(
        name=dataset.name,
        corpus=new_corpus,
        queries=new_queries,
        qrels=new_qrels,
        metadata={
            **dataset.metadata,
            "subsampled": True,
            "requested_corpus_size": corpus_size,
            "original_corpus_size": dataset.corpus_size,
            "seed": seed,
        },
    )
