"""Per-query retrieval metrics: Recall@k, MRR@k (reciprocal rank) and nDCG@k.

Each function scores one query; average over queries to obtain the reported value.
Rankings are document ids, best first. Duplicate ids and queries without any
relevant document are rejected, because both would silently distort the scores.
"""

from collections.abc import Collection, Mapping, Sequence
from math import log2


def _check(ranking: Sequence[str], has_relevant: bool, k: int) -> None:
    if k < 1:
        raise ValueError("k must be at least 1")
    if len(set(ranking)) != len(ranking):
        raise ValueError("ranking contains duplicate document ids")
    if not has_relevant:
        raise ValueError("query has no relevant documents")


def recall_at_k(ranking: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Fraction of all relevant documents found in the top k."""
    relevant = set(relevant)
    _check(ranking, bool(relevant), k)
    return len(relevant.intersection(ranking[:k])) / len(relevant)


def reciprocal_rank_at_k(
    ranking: Sequence[str], relevant: Collection[str], k: int
) -> float:
    """1 / rank of the first relevant document in the top k, else 0."""
    relevant = set(relevant)
    _check(ranking, bool(relevant), k)
    for rank, doc_id in enumerate(ranking[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranking: Sequence[str], relevance: Mapping[str, float], k: int) -> float:
    """nDCG with linear gain and a log2(rank + 1) discount.

    ``relevance`` maps document id to a non-negative grade; missing ids count as 0.
    The ideal ranking uses every judged document, not only the retrieved ones.
    """
    if any(grade < 0 for grade in relevance.values()):
        raise ValueError("relevance grades must be non-negative")
    _check(ranking, any(grade > 0 for grade in relevance.values()), k)

    def dcg(grades: Sequence[float]) -> float:
        return sum(g / log2(rank + 1) for rank, g in enumerate(grades, start=1))

    ideal = sorted(relevance.values(), reverse=True)[:k]
    return dcg([relevance.get(doc_id, 0.0) for doc_id in ranking[:k]]) / dcg(ideal)


def mean_reciprocal_rank_at_k(
    rankings: Mapping[str, Sequence[str]], qrels: Mapping[str, Collection[str]], k: int
) -> float:
    """MRR@k over every query in ``qrels``; both mappings must cover the same queries."""
    if not qrels:
        raise ValueError("qrels must not be empty")
    if rankings.keys() != qrels.keys():
        raise ValueError("rankings and qrels must contain the same query ids")
    return sum(reciprocal_rank_at_k(rankings[q], qrels[q], k) for q in qrels) / len(qrels)
