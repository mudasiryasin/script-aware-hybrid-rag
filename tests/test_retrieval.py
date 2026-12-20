"""Retriever behaviour on toy documents. No model is downloaded."""

from math import log

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from src.data.schemas import DocumentRecord
from src.retrieval.bm25 import BM25Retriever, tokenize
from src.retrieval.dense import DenseRetriever


def docs(**texts: str) -> list[DocumentRecord]:
    return [DocumentRecord(doc_id, text, "toy") for doc_id, text in texts.items()]


def ids(results) -> list[str]:
    return [r.doc_id for r in results]


def test_tokenizer_is_light():
    assert tokenize("Lahore, KA 2 mausam?") == ["lahore", "ka", "2", "mausam"]
    assert tokenize("لاہور کا موسم، کیسا ہے؟") == ["لاہور", "کا", "موسم", "کیسا", "ہے"]
    # Vowel marks stay inside the word, and Arabic yeh is not folded into Urdu yeh.
    assert tokenize("اُردُو") == ["اُردُو"]
    assert tokenize("علي") != tokenize("علی")


def test_bm25_score_matches_hand_calculation():
    # N=2, avgdl=3, df(x)=1: idf = ln(1 + 1.5/1.5) = ln 2
    # d1: tf=2, |d|=4: norm = 1.2 * (0.25 + 0.75 * 4/3) = 1.5; score = ln2 * 2*2.2 / 3.5
    results = BM25Retriever(docs(d1="x x y z", d2="y z")).retrieve("x", 10)
    assert ids(results) == ["d1"]
    assert results[0].score == pytest.approx(log(2) * 4.4 / 3.5)


def test_bm25_agrees_with_rank_bm25_given_the_same_idf():
    documents = docs(a="x y y z", b="x w", c="z z z w x q", d="q")
    ours = BM25Retriever(documents)
    reference = BM25Okapi([tokenize(d.text) for d in documents], k1=1.2, b=0.75)
    reference.idf = {term: ours.idf(term) for term in reference.idf}
    expected = dict(zip("abcd", reference.get_scores(["x", "z", "z", "q"]), strict=True))
    for result in ours.retrieve("x z z q", 10):
        assert result.score == pytest.approx(expected[result.doc_id])


def test_bm25_prefers_rare_terms_and_omits_unmatched_documents():
    retriever = BM25Retriever(docs(a="common rare", b="common word", c="common word", d="other"))
    assert ids(retriever.retrieve("common rare", 10)) == ["a", "b", "c"]
    assert retriever.retrieve("لاہور", 10) == []


def test_bm25_ties_and_order_do_not_depend_on_input_order():
    documents = docs(c="x y", a="x y", b="x y")
    forward = BM25Retriever(documents).retrieve("x", 10)
    assert ids(forward) == ["a", "b", "c"]
    assert forward == BM25Retriever(documents[::-1]).retrieve("x", 10)


class ToyEncoder:
    """Unit vectors on an angle read from the text."""

    def __init__(self):
        self.config = {"model": "toy"}
        self.passage_calls = 0

    def encode_queries(self, texts):
        angles = np.radians([float(t) for t in texts])
        return np.stack([np.cos(angles), np.sin(angles)], axis=1)

    def encode_passages(self, texts):
        self.passage_calls += 1
        return self.encode_queries(texts)


def test_dense_ranks_by_cosine_and_breaks_ties_by_id(tmp_path):
    retriever = DenseRetriever(ToyEncoder(), docs(far="90", b="30", a="30", near="10"), tmp_path)
    results = retriever.retrieve("0", 3)
    assert ids(results) == ["near", "a", "b"]
    assert results[0].score == pytest.approx(np.cos(np.radians(10)))
    assert results == retriever.retrieve("0", 3)


def test_dense_cache_is_reused_only_for_identical_inputs(tmp_path):
    encoder = ToyEncoder()
    first = DenseRetriever(encoder, docs(a="10", b="20"), tmp_path).retrieve("0", 2)
    assert DenseRetriever(encoder, docs(a="10", b="20"), tmp_path).retrieve("0", 2) == first
    assert encoder.passage_calls == 1
    DenseRetriever(encoder, docs(a="10", b="21"), tmp_path)
    encoder.config = {"model": "other"}
    DenseRetriever(encoder, docs(a="10", b="20"), tmp_path)
    assert encoder.passage_calls == 3


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_depth_is_rejected(k):
    with pytest.raises(ValueError):
        BM25Retriever(docs(a="x")).retrieve("x", k)
