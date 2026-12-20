"""Aggregation across Roman spellings, checked by hand, and result serialization."""

import pytest

from src.data.benchmark import Question, read_jsonl, to_query_records
from src.evaluation.evaluate import aggregate, evaluate_queries
from src.retrieval.interfaces import RetrievedDocument
from src.utils import write_jsonl

QUESTIONS = [
    Question("q1", "dev", "ur-1", "u1", "e1", "q1r1", "q1r2", "q1r3"),
    Question("q2", "dev", "ur-2", "u2", "e2", "q2r1", "q2r2", "q2r3"),
]
# Rank of the gold passage for each query text; absent means not retrieved.
GOLD_RANK = {"u1": 1, "u2": 1, "q1r1": 1, "q1r2": 2, "q2r1": 6}


class ScriptedRetriever:
    def retrieve(self, query, k):
        gold = "ur-1" if "1" in query[:2] else "ur-2"
        ranking = [f"en-{i}" for i in range(1, 8)]
        if query in GOLD_RANK:
            ranking.insert(GOLD_RANK[query] - 1, gold)
        return [RetrievedDocument(d, -float(i)) for i, d in enumerate(ranking)][:k]


@pytest.fixture
def records():
    queries = [record for q in QUESTIONS for record in to_query_records(q)]
    return evaluate_queries(ScriptedRetriever(), queries)


def test_records_keep_gold_rank(records):
    ranks = {r["query_id"]: r["gold_rank"] for r in records}
    assert ranks["q1-roman_2"] == 2
    assert ranks["q2-roman_1"] == 6
    assert ranks["q2-roman_3"] is None


def test_roman_mean_uses_questions_as_units(records):
    report = aggregate(records)
    assert report["questions"] == 2
    assert report["variants"]["urdu"]["mrr@10"] == 1.0
    # Recall@5: q1 = (1 + 1 + 0)/3, q2 = 0 -> 1/3
    assert report["variants"]["roman_mean"]["recall@5"] == pytest.approx(1 / 3)
    # MRR@10: q1 = (1 + 1/2 + 0)/3 = 1/2, q2 = (1/6)/3 = 1/18 -> 5/18
    assert report["variants"]["roman_mean"]["mrr@10"] == pytest.approx(5 / 18)
    assert report["variants"]["roman_1"]["recall@10"] == 1.0


def test_spelling_spread(records):
    spread = aggregate(records)["roman_spelling_spread"]
    # Spelling means for Recall@10 are 1, 1/2 and 0.
    assert spread["range_of_spelling_means"]["recall@10"] == pytest.approx(1.0)
    # Recall@5 differs between spellings for q1 only; Recall@10 for both questions.
    assert spread["share_of_questions_with_disagreement"] == {
        "recall@5": 0.5,
        "recall@10": 1.0,
    }
    # Recall@5: std of (1, 1, 0) is sqrt(2)/3, and 0 for q2.
    assert spread["mean_within_question_std"]["recall@5"] == pytest.approx(2**0.5 / 6)


def test_incomplete_or_duplicated_records_are_rejected(records):
    with pytest.raises(ValueError):
        aggregate(records[:-1])
    with pytest.raises(ValueError):
        aggregate([*records, records[0]])


def test_records_survive_serialization(records, tmp_path):
    path = tmp_path / "rankings.jsonl"
    write_jsonl(path, records)
    assert aggregate(read_jsonl(path)) == aggregate(records)
