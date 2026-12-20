"""Common contract for retrievers. No retriever is implemented in Phase 1."""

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
