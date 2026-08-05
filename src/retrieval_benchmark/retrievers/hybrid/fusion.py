"""Ranked-list fusion methods for hybrid retrieval."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from retrieval_benchmark.core.result import RankedDocument
from retrieval_benchmark.core.registry import Registry
from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)

fusion_registry: Registry[type] = Registry("fusion")


def register_fusion(name: str):
    return fusion_registry.register(name)


class ReciprocalRankFusion:
    """Reciprocal Rank Fusion (Cormack et al.).

    score(d) = Σ 1 / (k + rank_i(d))
    """

    name = "rrf"

    def __init__(self, k: int = 60) -> None:
        self.k = k

    def fuse(
        self,
        ranked_lists: Sequence[Sequence[RankedDocument]],
        top_k: int,
    ) -> list[RankedDocument]:
        scores: dict[str, float] = defaultdict(float)
        texts: dict[str, str | None] = {}
        for ranked in ranked_lists:
            for rd in ranked:
                scores[rd.doc_id] += 1.0 / (self.k + rd.rank)
                if rd.doc_id not in texts and rd.text is not None:
                    texts[rd.doc_id] = rd.text

        ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            RankedDocument(doc_id=did, rank=rank, score=score, text=texts.get(did))
            for rank, (did, score) in enumerate(ordered, start=1)
        ]


class WeightedScoreFusion:
    """Weighted combination of normalized scores.

    Each list's scores are min-max normalized to [0, 1], then combined:
        score(d) = Σ w_i * norm_score_i(d)
    """

    name = "weighted"

    def __init__(self, weights: list[float] | None = None) -> None:
        self.weights = weights  # None → equal weights

    def fuse(
        self,
        ranked_lists: Sequence[Sequence[RankedDocument]],
        top_k: int,
    ) -> list[RankedDocument]:
        n = len(ranked_lists)
        weights = self.weights or [1.0 / n] * n
        if len(weights) != n:
            raise ValueError(f"Expected {n} weights, got {len(weights)}")

        scores: dict[str, float] = defaultdict(float)
        texts: dict[str, str | None] = {}

        for w, ranked in zip(weights, ranked_lists):
            if not ranked:
                continue
            raw = [rd.score for rd in ranked]
            lo, hi = min(raw), max(raw)
            span = hi - lo if hi > lo else 1.0
            for rd in ranked:
                norm = (rd.score - lo) / span
                scores[rd.doc_id] += w * norm
                if rd.doc_id not in texts and rd.text is not None:
                    texts[rd.doc_id] = rd.text

        ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            RankedDocument(doc_id=did, rank=rank, score=score, text=texts.get(did))
            for rank, (did, score) in enumerate(ordered, start=1)
        ]


class LinearInterpolationFusion:
    """Linear interpolation of (optionally normalized) scores from exactly two lists.

    score(d) = α * score_0(d) + (1 - α) * score_1(d)
    Missing documents receive score 0 for that list.
    """

    name = "linear"

    def __init__(self, alpha: float = 0.5, normalize: bool = True) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = alpha
        self.normalize = normalize

    def fuse(
        self,
        ranked_lists: Sequence[Sequence[RankedDocument]],
        top_k: int,
    ) -> list[RankedDocument]:
        if len(ranked_lists) != 2:
            raise ValueError("LinearInterpolationFusion requires exactly 2 ranked lists")

        def _to_map(ranked: Sequence[RankedDocument]) -> dict[str, float]:
            if not ranked:
                return {}
            m = {rd.doc_id: rd.score for rd in ranked}
            if self.normalize:
                lo, hi = min(m.values()), max(m.values())
                span = hi - lo if hi > lo else 1.0
                m = {k: (v - lo) / span for k, v in m.items()}
            return m

        map0 = _to_map(ranked_lists[0])
        map1 = _to_map(ranked_lists[1])
        all_ids = set(map0) | set(map1)
        texts: dict[str, str | None] = {}
        for ranked in ranked_lists:
            for rd in ranked:
                if rd.doc_id not in texts and rd.text is not None:
                    texts[rd.doc_id] = rd.text

        scores = {
            did: self.alpha * map0.get(did, 0.0) + (1 - self.alpha) * map1.get(did, 0.0)
            for did in all_ids
        }
        ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            RankedDocument(doc_id=did, rank=rank, score=score, text=texts.get(did))
            for rank, (did, score) in enumerate(ordered, start=1)
        ]


# Register
@register_fusion("rrf")
class _RRF(ReciprocalRankFusion):
    pass


@register_fusion("weighted")
class _Weighted(WeightedScoreFusion):
    pass


@register_fusion("linear")
class _Linear(LinearInterpolationFusion):
    pass


def get_fusion(name: str, **kwargs):
    from retrieval_benchmark.core.exceptions import ConfigurationError
    if not fusion_registry.contains(name):
        available = ", ".join(fusion_registry.keys()) or "(none)"
        raise ConfigurationError(f"Unknown fusion '{name}'. Available: {available}")
    cls = fusion_registry.get(name)
    return cls(**kwargs)
