"""S1: plain BM25 over passage text.

Tokenization is deliberately light: Unicode NFC, lowercasing, and splitting into runs of
letters, digits and Arabic-script vowel marks. There is no stemming, stop-word removal,
letter folding (e.g. Arabic versus Urdu yeh) or transliteration.

Score of document d for query q, summed over query tokens t (repeats count):

    idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

k1 = 1.2 and b = 0.75 are conventional defaults and were not tuned.
"""

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from math import log

from src.data.schemas import DocumentRecord
from src.retrieval.interfaces import RetrievedDocument, top_k

# Arabic vowel marks are not matched by \w and would otherwise split words.
_TOKEN = re.compile(r"(?:\w|[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED])+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFC", text).lower())


class BM25Retriever:
    def __init__(
        self, documents: Sequence[DocumentRecord], k1: float = 1.2, b: float = 0.75
    ) -> None:
        if not documents:
            raise ValueError("documents must not be empty")
        self.k1 = k1
        self.b = b
        counts = {d.doc_id: Counter(tokenize(d.text)) for d in documents}
        if len(counts) != len(documents):
            raise ValueError("duplicate document ids")
        lengths = {doc_id: c.total() for doc_id, c in counts.items()}
        average = sum(lengths.values()) / len(lengths)
        if average == 0:
            raise ValueError("documents contain no tokens")
        self._length_norm = {
            doc_id: k1 * (1 - b + b * length / average) for doc_id, length in lengths.items()
        }
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        for doc_id, terms in counts.items():
            for term, frequency in terms.items():
                self._postings[term][doc_id] = frequency

    def idf(self, term: str) -> float:
        df = len(self._postings.get(term, ()))
        return log(1 + (len(self._length_norm) - df + 0.5) / (df + 0.5))

    def retrieve(self, query: str, k: int) -> list[RetrievedDocument]:
        """Return up to k documents. Documents sharing no token with the query are omitted."""
        scores: dict[str, float] = defaultdict(float)
        for term in tokenize(query):
            idf = self.idf(term)
            for doc_id, tf in self._postings.get(term, {}).items():
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + self._length_norm[doc_id])
        return top_k(scores.items(), k)
