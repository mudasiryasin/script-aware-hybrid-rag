"""Experiment A benchmark: masoodd/roman-urdu-retrieval-queries (Ahmed, 2026).

Raw files are pinned to a revision, checksum-verified and never modified.
"""

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.data.schemas import DocumentRecord, QueryRecord, ScriptVariant
from src.utils import fetch_verified

DATASET = "masoodd/roman-urdu-retrieval-queries"
REVISION = "5dc2f79e459c0783fa2b16eb2080717df6cd3e5b"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
SOURCE_SHA256 = {
    "queries.jsonl": "a87675de1657d000177e040d417fc133228166b60c0a1b3754c84cfc86193548",
    "corpus.jsonl": "df0b50283b857f2da64383d49c429f90b8e492de1fdc823a3392159ab39dbca8",
}
LICENSES = {
    "queries.jsonl": "CC BY 4.0, Masood Ahmed (2026)",
    "corpus.jsonl": "CC BY-SA 4.0, Wikipedia contributors",
}
EXPECTED_SPLITS = {"dev": 100, "test": 200}
EXPECTED_PASSAGES = {"en": 2000, "ur": 1674}


class LockedSplitError(RuntimeError):
    """Raised when the final test split is requested without an explicit unlock."""


@dataclass(frozen=True)
class Question:
    """One information need with every query form supplied by the source."""

    question_id: str
    split: str
    gold_passage_id: str
    urdu: str
    english: str
    roman_1: str
    roman_2: str
    roman_3: str


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def fetch_raw(raw_dir: Path) -> dict[str, Path]:
    """Download (if absent) and verify the raw source files."""
    return {
        name: fetch_verified(f"{BASE_URL}/{name}", raw_dir / f"roman_urdu_{name}", sha256)
        for name, sha256 in SOURCE_SHA256.items()
    }


def load_benchmark(raw_dir: Path) -> tuple[list[Question], list[DocumentRecord]]:
    """Return all questions (both splits) and passages, after validation."""
    paths = fetch_raw(raw_dir)
    questions = [
        Question(
            question_id=row["id"],
            split=row["split"],
            gold_passage_id=row["gold_id"],
            **{f: row[f] for f in ("urdu", "english", "roman_1", "roman_2", "roman_3")},
        )
        for row in read_jsonl(paths["queries.jsonl"])
    ]
    passages = [
        DocumentRecord(
            doc_id=row["id"],
            text=row["text"],
            source_dataset=f"{DATASET}@{REVISION}",
            title=row["title"],
            language=row["lang"],
        )
        for row in read_jsonl(paths["corpus.jsonl"])
    ]
    validate_benchmark(questions, passages)
    return questions, passages


def validate_benchmark(
    questions: Sequence[Question],
    passages: Sequence[DocumentRecord],
    expected_splits: dict[str, int] = EXPECTED_SPLITS,
    expected_passages: dict[str, int] = EXPECTED_PASSAGES,
) -> None:
    """Raise ValueError if the benchmark violates an invariant the experiments rely on."""
    splits = Counter(q.split for q in questions)
    if splits != expected_splits:
        raise ValueError(f"unexpected split sizes: {dict(splits)}")
    languages = Counter(p.language for p in passages)
    if languages != expected_passages:
        raise ValueError(f"unexpected passage counts: {dict(languages)}")
    if len({q.question_id for q in questions}) != len(questions):
        raise ValueError("duplicate question ids")
    language_of = {p.doc_id: p.language for p in passages}
    if len(language_of) != len(passages):
        raise ValueError("duplicate passage ids")
    for q in questions:
        if language_of.get(q.gold_passage_id) != "ur":
            raise ValueError(f"{q.question_id}: gold passage missing or not Urdu")
        if not all(t.strip() for t in (q.urdu, q.english, q.roman_1, q.roman_2, q.roman_3)):
            raise ValueError(f"{q.question_id}: empty query text")


def select_split(
    questions: Sequence[Question], split: str = "dev", *, unlock_test: bool = False
) -> list[Question]:
    """Return one split. The test split is locked until the architecture is frozen."""
    if split not in EXPECTED_SPLITS:
        raise ValueError(f"unknown split: {split}")
    if split == "test" and not unlock_test:
        raise LockedSplitError(
            "the test split is reserved for the final evaluation of a frozen system"
        )
    return [q for q in questions if q.split == split]


def to_query_records(question: Question) -> list[QueryRecord]:
    """Expand a question into its Urdu query and three Roman-Urdu spellings."""
    shared = {
        "information_need_id": question.question_id,
        "source_query_text": question.urdu,
        "relevant_doc_id": question.gold_passage_id,
        "source_dataset": f"{DATASET}@{REVISION}",
        "source_record_id": question.question_id,
        "source_text_origin": "llm_generated",
        "split": question.split,
    }
    urdu = QueryRecord(
        query_id=f"{question.question_id}-urdu",
        script_variant=ScriptVariant.URDU,
        query_text=question.urdu,
        variant_origin="original",
        **shared,
    )
    roman = [
        QueryRecord(
            query_id=f"{question.question_id}-roman_{index}",
            script_variant=ScriptVariant.ROMAN_URDU,
            variant_index=index,
            query_text=text,
            variant_origin="generated",
            variant_method="GPT-4o spelling variant, supplied by the dataset author",
            **shared,
        )
        for index, text in enumerate(
            (question.roman_1, question.roman_2, question.roman_3), start=1
        )
    ]
    return [urdu, *roman]
