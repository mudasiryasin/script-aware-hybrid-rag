"""Metrics checked against values worked out by hand on synthetic toy rankings."""

import pytest

from src.evaluation.metrics import (
    mean_reciprocal_rank_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)

RANKING = ["d1", "d2", "d3", "d4", "d5"]


@pytest.mark.parametrize("k, expected", [(1, 0.0), (2, 1 / 3), (4, 2 / 3), (5, 2 / 3)])
def test_recall(k, expected):
    # Relevant: ranks 2 and 4, plus d9 which is never retrieved.
    assert recall_at_k(RANKING, {"d2", "d4", "d9"}, k) == pytest.approx(expected)


@pytest.mark.parametrize("k, expected", [(2, 0.0), (3, 1 / 3), (5, 1 / 3)])
def test_reciprocal_rank_uses_first_hit_and_cutoff(k, expected):
    assert reciprocal_rank_at_k(RANKING, {"d3", "d5"}, k) == pytest.approx(expected)


def test_mrr_averages_over_all_queries_including_misses():
    rankings = {"q1": ["a", "b"], "q2": ["b", "a"], "q3": ["b", "c"]}
    qrels = {"q1": {"a"}, "q2": {"a"}, "q3": {"a"}}
    # (1 + 1/2 + 0) / 3
    assert mean_reciprocal_rank_at_k(rankings, qrels, 10) == pytest.approx(0.5)


def test_mrr_rejects_missing_queries():
    with pytest.raises(ValueError):
        mean_reciprocal_rank_at_k({"q1": ["a"]}, {"q1": {"a"}, "q2": {"a"}}, 10)


@pytest.mark.parametrize(
    "position, expected",
    # One relevant document: nDCG = 1 / log2(rank + 1).
    [(1, 1.0), (2, 0.6309297536), (3, 0.5), (4, 0.4306765581)],
)
def test_ndcg_single_relevant(position, expected):
    assert ndcg_at_k(RANKING, {f"d{position}": 1}, 5) == pytest.approx(expected)


def test_ndcg_two_relevant_binary():
    # DCG  = 1/log2(3) + 1/log2(5) = 0.6309298 + 0.4306766 = 1.0616063
    # IDCG = 1 + 1/log2(3)         = 1.6309298
    assert ndcg_at_k(RANKING, {"d2": 1, "d4": 1}, 5) == pytest.approx(0.6509209)


def test_ndcg_graded():
    # DCG  = 1/1 + 0 + 2/2 = 2
    # IDCG = 2/1 + 1/log2(3) = 2.6309298
    assert ndcg_at_k(RANKING, {"d1": 1, "d3": 2}, 3) == pytest.approx(0.7601876)


def test_ndcg_ideal_counts_unretrieved_documents():
    # DCG = 1; IDCG = 1 + 1/log2(3) = 1.6309298
    assert ndcg_at_k(RANKING, {"d1": 1, "d9": 1}, 5) == pytest.approx(0.6131472)


def test_ndcg_cutoff_excludes_lower_ranks():
    assert ndcg_at_k(RANKING, {"d3": 1}, 2) == 0.0


def test_empty_ranking_scores_zero():
    assert recall_at_k([], {"a"}, 5) == 0.0
    assert reciprocal_rank_at_k([], {"a"}, 5) == 0.0
    assert ndcg_at_k([], {"a": 1}, 5) == 0.0


@pytest.mark.parametrize("ranking, relevant, k", [
    (["a"], {"a"}, 0),
    (["a", "a"], {"a"}, 5),
    (["a"], set(), 5),
])
def test_invalid_input_is_rejected(ranking, relevant, k):
    with pytest.raises(ValueError):
        recall_at_k(ranking, relevant, k)
    with pytest.raises(ValueError):
        reciprocal_rank_at_k(ranking, relevant, k)
    with pytest.raises(ValueError):
        ndcg_at_k(ranking, {d: 1 for d in relevant}, k)


def test_ndcg_rejects_negative_grades():
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": 1, "b": -1}, 5)
