"""Common contract and ranking rule for all retrievers."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RetrievedDocument:
    """One ranked result. Higher scores are better."""

    doc_id: str
    score: float


class Retriever(Protocol):
    """Anything that returns documents for a query, best first, without duplicates."""

    def retrieve(self, query: str, k: int) -> list[RetrievedDocument]: ...


def top_k(scores: Iterable[tuple[str, float]], k: int) -> list[RetrievedDocument]:
    """Rank by descending score. Ties are broken by ascending document id.

    The tie rule never looks at relevance, so rankings are deterministic and unbiased
    towards the gold passage.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    ranked = sorted(scores, key=lambda item: (-item[1], item[0]))[:k]
    return [RetrievedDocument(doc_id, float(score)) for doc_id, score in ranked]
