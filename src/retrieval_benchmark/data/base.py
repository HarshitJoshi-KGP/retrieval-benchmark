"""Core data structures for IR datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass(frozen=True, slots=True)
class Document:
    """A single corpus document."""

    doc_id: str
    text: str
    title: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def content(self) -> str:
        """Return text used for indexing / embedding (title + body)."""
        if self.title:
            return f"{self.title} {self.text}".strip()
        return self.text


@dataclass(frozen=True, slots=True)
class Query:
    """A single evaluation query."""

    query_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


# qrels: query_id → {doc_id → relevance_grade}
Qrels = dict[str, dict[str, int]]


@dataclass
class IRDataset:
    """In-memory IR dataset: corpus, queries, and relevance judgments.

    This is the concrete working representation used by retrievers and
    evaluators. Loaders produce IRDataset instances; subsampling returns
    new IRDataset instances.
    """

    name: str
    corpus: list[Document]
    queries: list[Query]
    qrels: Qrels
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._doc_index: dict[str, Document] | None = None
        self._query_index: dict[str, Query] | None = None

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def corpus_size(self) -> int:
        return len(self.corpus)

    @property
    def num_queries(self) -> int:
        return len(self.queries)

    def get_document(self, doc_id: str) -> Document | None:
        if self._doc_index is None:
            self._doc_index = {d.doc_id: d for d in self.corpus}
        return self._doc_index.get(doc_id)

    def get_query(self, query_id: str) -> Query | None:
        if self._query_index is None:
            self._query_index = {q.query_id: q for q in self.queries}
        return self._query_index.get(query_id)

    def iter_corpus(self) -> Iterator[Document]:
        return iter(self.corpus)

    def iter_queries(self) -> Iterator[Query]:
        return iter(self.queries)

    def relevant_docs(self, query_id: str) -> dict[str, int]:
        """Return {doc_id: grade} for a query (empty dict if unknown)."""
        return self.qrels.get(query_id, {})

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def corpus_as_dicts(self) -> list[dict[str, Any]]:
        """BEIR-style list of dicts (useful for some external tools)."""
        return [
            {
                "_id": d.doc_id,
                "title": d.title or "",
                "text": d.text,
                **d.metadata,
            }
            for d in self.corpus
        ]

    def queries_as_dicts(self) -> list[dict[str, str]]:
        return [{"_id": q.query_id, "text": q.text} for q in self.queries]

    def summary(self) -> dict[str, Any]:
        n_qrels = sum(len(v) for v in self.qrels.values())
        return {
            "name": self.name,
            "corpus_size": self.corpus_size,
            "num_queries": self.num_queries,
            "num_qrel_entries": n_qrels,
            "metadata": self.metadata,
        }
