"""Dataset audits checked on toy data, and the download helper's safety rules."""

import hashlib

import pandas as pd
import pytest

from scripts.audit_retrieval_benchmark import audit as audit_benchmark
from scripts.audit_uqa_passages import audit as audit_uqa
from src.utils import fetch_verified


def test_uqa_audit_merges_versions_of_one_paragraph():
    # Three context strings, two underlying paragraphs. Paragraph 0 has two versions:
    # "x y" holds the answers of q1 and q2, "x z" only that of q1.
    squad = pd.DataFrame(
        [("q1", 0, "T"), ("q2", 0, "T"), ("q3", 1, "T"), ("q4", 1, "T")],
        columns=["id", "paragraph", "squad_title"],
    )
    uqa = pd.DataFrame(
        [
            ("q1", "ٹ", "x y", "x", False),
            ("q2", "ٹ", "x z", "y", False),
            ("q3", "ٹ", "w", "missing", False),
            ("q4", "ٹ", "w", "", True),
        ],
        columns=["id", "title", "context", "answer", "is_impossible"],
    )
    report = audit_uqa(uqa, squad)
    assert report["uqa_distinct_context_strings"] == 3
    assert report["squad_paragraphs_represented_in_uqa"] == 2
    assert report["context_versions_per_paragraph"]["max"] == 2
    assert report["answerable_distinct_question_ids"] == 3
    assert report["answerable_ids_with_answer_in_best_version"] == 2
    assert report["titles_map_one_to_one"]


def test_benchmark_audit_reports_bad_gold_labels():
    text = {"urdu": "ا", "english": "a", "roman_1": "a", "roman_2": "b", "roman_3": "c"}
    queries = [
        {"id": "1", "split": "dev", "gold_id": "ur-1", **text},
        {"id": "2", "split": "test", "gold_id": "en-1", **text},
        {"id": "3", "split": "test", "gold_id": "absent", **text, "roman_3": "B"},
    ]
    corpus = [
        {"id": "ur-1", "lang": "ur", "text": "ا"},
        {"id": "en-1", "lang": "en", "text": "a"},
    ]
    report = audit_benchmark(queries, corpus)
    assert report["gold_ids_missing_from_corpus"] == 1
    assert report["gold_passages_not_urdu"] == 2
    assert report["queries_with_three_distinct_roman_spellings"] == 2


def test_fetch_verifies_and_never_overwrites(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"data")
    digest = hashlib.sha256(b"data").hexdigest()
    target = tmp_path / "raw" / "copy.txt"
    assert fetch_verified(source.as_uri(), target, digest).read_bytes() == b"data"

    target.write_bytes(b"changed locally")
    with pytest.raises(ValueError):
        fetch_verified(source.as_uri(), target, digest)
    assert target.read_bytes() == b"changed locally"
