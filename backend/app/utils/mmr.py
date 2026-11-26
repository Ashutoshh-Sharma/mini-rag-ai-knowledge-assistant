import math
from dataclasses import dataclass
from typing import Sequence

from app.schemas.vector import VectorSearchMatch


@dataclass(frozen=True)
class MMRSelection:
    """Result of Maximal Marginal Relevance selection for a candidate chunk."""

    match: VectorSearchMatch
    mmr_score: float


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b

    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def _lexical_jaccard_similarity(text_a: str, text_b: str) -> float:
    """Fallback text similarity when embedding vectors are unavailable."""
    tokens_a = set(text_a.lower().split())
    tokens_b = set(text_b.lower().split())
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _pair_similarity(item_a: VectorSearchMatch, item_b: VectorSearchMatch) -> float:
    if item_a.vector and item_b.vector:
        return cosine_similarity(item_a.vector, item_b.vector)
    return _lexical_jaccard_similarity(item_a.payload.text, item_b.payload.text)


def select_mmr_candidates(
    query_vector: Sequence[float],
    candidates: list[VectorSearchMatch],
    lambda_mult: float = 0.7,
    top_n: int | None = None,
) -> list[MMRSelection]:
    """Select diverse yet relevant candidates using Maximal Marginal Relevance.

    MMR(d) = lambda * Sim(query, d) - (1 - lambda) * max_{s in Selected} Sim(d, s)
    Higher lambda (toward 1.0) favors pure query relevance; lower lambda (toward 0.0)
    penalizes candidates similar to already-selected chunks to reduce redundancy.
    """
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("MMR lambda_mult must be between 0.0 and 1.0.")
    if not candidates:
        return []

    target_count = len(candidates) if top_n is None else min(max(top_n, 0), len(candidates))
    if target_count == 0:
        return []

    # Compute query relevance per candidate (vector cosine when available, else Qdrant score).
    query_sims: dict[int, float] = {}
    for idx, cand in enumerate(candidates):
        if cand.vector and len(cand.vector) == len(query_vector):
            query_sims[idx] = cosine_similarity(query_vector, cand.vector)
        else:
            query_sims[idx] = float(cand.score)

    selected_indices: list[int] = []
    selections: list[MMRSelection] = []
    remaining = set(range(len(candidates)))

    while remaining and len(selections) < target_count:
        best_idx: int | None = None
        best_mmr = float("-inf")

        for idx in sorted(remaining):
            rel = query_sims[idx]
            if not selected_indices:
                mmr_val = rel
            else:
                max_redundancy = max(
                    _pair_similarity(candidates[idx], candidates[sel_idx])
                    for sel_idx in selected_indices
                )
                mmr_val = lambda_mult * rel - (1.0 - lambda_mult) * max_redundancy

            if mmr_val > best_mmr:
                best_mmr = mmr_val
                best_idx = idx

        assert best_idx is not None
        selected_indices.append(best_idx)
        remaining.remove(best_idx)
        selections.append(MMRSelection(match=candidates[best_idx], mmr_score=best_mmr))

    return selections

