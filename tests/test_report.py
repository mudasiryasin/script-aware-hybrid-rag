"""The pilot report uses development results only and reproduces the saved numbers."""

import pytest

from scripts.report_pilot import README_END, README_START, analyze, update_readme
from src.evaluation.evaluate import METRICS


def record(variant: str, text: str, rank: int | None, split: str = "dev") -> dict:
    return {
        "split": split,
        "query_id": f"q1-{variant}",
        "information_need_id": "q1",
        "variant": variant,
        "query_text": text,
        "gold_passage_id": "ur-1",
        "gold_rank": rank,
        "results": [{"passage_id": "en-1"}],
    }


TEXTS = {"ur-1": "جنگ 1916", "en-1": "the jang"}


def test_error_analysis_counts_shared_tokens():
    report = analyze(
        [
            record("urdu", "جنگ 1916", 1),
            record("roman_1", "jang 1916", 9),
            record("roman_2", "jang", None),
        ],
        TEXTS,
    )
    assert report["mean_share_of_query_tokens_in_gold"] == {"urdu": 1.0, "roman": 0.25}
    assert report["roman_queries_sharing_no_token_with_gold"] == 1
    assert report["roman_queries_with_gold_in_top_10"] == 1
    assert report["roman_queries_that_found_gold"][0]["shared_tokens"] == ["1916"]
    assert report["tokens_most_often_matched_in_top_ranked_passage_for_roman"] == [
        {"token": "jang", "queries": 2}
    ]


def test_error_analysis_refuses_test_results():
    with pytest.raises(ValueError):
        analyze([record("urdu", "جنگ", 1, split="test")], TEXTS)


def test_readme_table_is_replaced_in_place(tmp_path):
    path = tmp_path / "README.md"
    path.write_text(f"before\n{README_START}\nold\n{README_END}\nafter\n", encoding="utf-8")
    scores = dict.fromkeys(METRICS, 0.5)
    names = ("urdu", "roman_1", "roman_2", "roman_3", "roman_mean")
    update_readme(path, dict.fromkeys(names, scores))
    text = path.read_text(encoding="utf-8")
    assert "old" not in text
    assert text.startswith("before\n") and text.endswith("after\n")
    assert "| Urdu script | 0.500 | 0.500 | 0.500 | 0.500 |" in text
