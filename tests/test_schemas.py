"""Benchmark record validation, using invented toy records."""

from dataclasses import asdict, replace

import pytest

from src.data.schemas import QueryRecord, ScriptVariant, validate_matched_queries

URDU = QueryRecord(
    query_id="toy-1-ur",
    information_need_id="toy-1",
    script_variant="urdu",
    query_text="پاکستان کا دارالحکومت کیا ہے؟",
    source_query_text="پاکستان کا دارالحکومت کیا ہے؟",
    relevant_doc_id="toy-doc-1",
    answer_text="اسلام آباد",
    source_dataset="toy",
    source_record_id="1",
    source_text_origin="human_written",
    variant_origin="original",
)
ROMAN_1 = replace(
    URDU,
    query_id="toy-1-ro1",
    script_variant="roman_urdu",
    query_text="Pakistan ka darulhukumat kya hai?",
    variant_origin="transliterated",
    variant_method="toy example",
)
ROMAN_2 = replace(
    ROMAN_1,
    query_id="toy-1-ro2",
    query_text="Pakistan ka darul hakoomat kia hai?",
    variant_index=2,
)
MIXED = replace(
    URDU,
    query_id="toy-1-cm",
    script_variant="code_mixed",
    query_text="Pakistan ka capital kya hai?",
    variant_origin="generated",
    variant_method="toy example",
)
TWO_SPELLINGS = {ScriptVariant.URDU: 1, ScriptVariant.ROMAN_URDU: 2}


def test_several_roman_spellings_are_valid():
    validate_matched_queries([URDU, ROMAN_1, ROMAN_2], TWO_SPELLINGS)


def test_code_mixed_variant_is_valid_when_expected():
    validate_matched_queries(
        [URDU, ROMAN_1, ROMAN_2, MIXED], TWO_SPELLINGS | {ScriptVariant.CODE_MIXED: 1}
    )


def test_gold_answer_is_optional():
    assert replace(URDU, answer_text="").answer_text == ""


def test_record_survives_dict_round_trip():
    assert QueryRecord(**asdict(ROMAN_2)) == ROMAN_2


@pytest.mark.parametrize(
    "records",
    [
        [URDU, ROMAN_1],
        [URDU, ROMAN_1, ROMAN_2, MIXED],
        [URDU, ROMAN_1, replace(ROMAN_2, variant_index=1)],
        [URDU, ROMAN_1, replace(ROMAN_2, query_id=ROMAN_1.query_id)],
        [URDU, ROMAN_1, replace(ROMAN_2, relevant_doc_id="toy-doc-2")],
        [URDU, ROMAN_1, replace(ROMAN_2, split="test")],
    ],
    ids=[
        "missing spelling",
        "unexpected script",
        "repeated index",
        "duplicate id",
        "different gold",
        "different split",
    ],
)
def test_broken_pairing_is_rejected(records):
    with pytest.raises(ValueError):
        validate_matched_queries(records, TWO_SPELLINGS)


@pytest.mark.parametrize(
    "base, change",
    [
        (URDU, {"script_variant": "english"}),
        (URDU, {"query_text": " "}),
        (URDU, {"query_text": "تبدیل شدہ"}),
        (URDU, {"variant_index": 0}),
        (ROMAN_1, {"variant_method": ""}),
    ],
    ids=["unknown variant", "empty text", "altered original", "bad index", "no method"],
)
def test_invalid_record_is_rejected(base, change):
    with pytest.raises(ValueError):
        replace(base, **change)
