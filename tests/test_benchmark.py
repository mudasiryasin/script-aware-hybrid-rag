"""Experiment A invariants and the test-split lock.

Invariants are checked on a tiny benchmark that always runs, and on the real files when
they have been downloaded.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from scripts.run_baselines import main, parse_args
from src.data import benchmark
from src.data.benchmark import Question, LockedSplitError
from src.data.schemas import DocumentRecord, ScriptVariant, validate_matched_queries

RAW_DIR = Path("data/raw")


def question(number: int, split: str) -> Question:
    return Question(f"q{number}", split, f"ur-{number}", "سوال", "question", "sawal", "sawaal", "swal")


QUESTIONS = [question(1, "dev"), question(2, "test")]
PASSAGES = [
    DocumentRecord("ur-1", "متن", "toy"),
    DocumentRecord("ur-2", "متن", "toy"),
    DocumentRecord("en-1", "text", "toy", language="en"),
]
SIZES = {"expected_splits": {"dev": 1, "test": 1}, "expected_passages": {"ur": 2, "en": 1}}


def test_toy_benchmark_is_valid():
    benchmark.validate_benchmark(QUESTIONS, PASSAGES, **SIZES)


@pytest.mark.parametrize(
    "questions, passages",
    [
        (QUESTIONS[:1], PASSAGES),
        ([QUESTIONS[0], replace(QUESTIONS[1], question_id="q1")], PASSAGES),
        ([QUESTIONS[0], replace(QUESTIONS[1], gold_passage_id="absent")], PASSAGES),
        ([QUESTIONS[0], replace(QUESTIONS[1], gold_passage_id="en-1")], PASSAGES),
        ([QUESTIONS[0], replace(QUESTIONS[1], roman_3=" ")], PASSAGES),
        (QUESTIONS, [PASSAGES[0], replace(PASSAGES[1], doc_id="ur-1"), PASSAGES[2]]),
        (QUESTIONS, PASSAGES[:2]),
    ],
    ids=[
        "split size",
        "duplicate question",
        "missing gold",
        "English gold",
        "empty spelling",
        "duplicate passage",
        "corpus size",
    ],
)
def test_broken_benchmark_is_rejected(questions, passages):
    with pytest.raises(ValueError):
        benchmark.validate_benchmark(questions, passages, **SIZES)


@pytest.mark.skipif(
    not (RAW_DIR / "roman_urdu_corpus.jsonl").exists(),
    reason="raw files absent; run python -m scripts.prepare_benchmark",
)
def test_real_benchmark_invariants():
    questions, passages = benchmark.load_benchmark(RAW_DIR)  # validates counts and gold ids
    assert len(questions) == len({q.question_id for q in questions}) == 300
    assert len(passages) == len({p.doc_id for p in passages}) == 3674
    assert len(benchmark.select_split(questions)) == 100
    assert all(len({q.roman_1, q.roman_2, q.roman_3}) == 3 for q in questions)
    validate_matched_queries(
        [r for q in questions for r in benchmark.to_query_records(q)],
        {ScriptVariant.URDU: 1, ScriptVariant.ROMAN_URDU: 3},
    )


def test_split_defaults_to_dev():
    assert parse_args(["bm25"]).split == "dev"
    assert [q.question_id for q in benchmark.select_split(QUESTIONS)] == ["q1"]


def test_test_split_needs_explicit_unlock():
    with pytest.raises(LockedSplitError):
        benchmark.select_split(QUESTIONS, "test")
    assert len(benchmark.select_split(QUESTIONS, "test", unlock_test=True)) == 1


def test_runner_refuses_locked_test_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "load_benchmark", lambda _: (QUESTIONS, PASSAGES))
    with pytest.raises(LockedSplitError):
        main(["bm25", "--split", "test", "--output-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_runner_uses_only_dev_questions_and_serializes_results(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "load_benchmark", lambda _: (QUESTIONS, PASSAGES))
    main(["bm25", "--output-dir", str(tmp_path)])
    assert {p.name for p in tmp_path.iterdir()} == {
        "bm25_dev_metrics.json",
        "bm25_dev_rankings.jsonl",
        "summary_dev.csv",
    }
    rows = benchmark.read_jsonl(tmp_path / "bm25_dev_rankings.jsonl")
    assert {row["information_need_id"] for row in rows} == {"q1"}
    assert len(rows) == 4
    assert rows[0]["query_text"] == "سوال"
    summary = (tmp_path / "summary_dev.csv").read_text(encoding="utf-8").splitlines()
    assert summary[1] == "bm25,urdu,1,0.0000,0.0000,0.0000,0.0000"
