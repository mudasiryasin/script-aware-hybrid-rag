"""Typed records for the matched cross-script benchmark (see data/README.md)."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class ScriptVariant(StrEnum):
    URDU = "urdu"
    ROMAN_URDU = "roman_urdu"
    CODE_MIXED = "code_mixed"


class VariantOrigin(StrEnum):
    """How query_text was obtained from source_query_text, whoever did it."""

    ORIGINAL = "original"  # identical to source_query_text; NOT a claim of human authorship
    TRANSLITERATED = "transliterated"
    GENERATED = "generated"
    MANUALLY_EDITED = "manually_edited"


class SourceTextOrigin(StrEnum):
    """How the source dataset itself produced source_query_text."""

    HUMAN_WRITTEN = "human_written"
    MACHINE_TRANSLATED = "machine_translated"
    LLM_GENERATED = "llm_generated"
    UNDOCUMENTED = "undocumented"


def _require_text(record: object, *fields: str) -> None:
    for field in fields:
        if not getattr(record, field).strip():
            raise ValueError(f"{field} must not be empty")


@dataclass(frozen=True)
class DocumentRecord:
    """One retrievable passage."""

    doc_id: str
    text: str
    source_dataset: str
    title: str = ""
    language: str = "ur"

    def __post_init__(self) -> None:
        _require_text(self, "doc_id", "text", "source_dataset", "language")


@dataclass(frozen=True)
class QueryRecord:
    """One surface form of one information need."""

    query_id: str
    information_need_id: str
    script_variant: ScriptVariant
    query_text: str
    source_query_text: str
    relevant_doc_id: str
    source_dataset: str
    source_record_id: str
    source_text_origin: SourceTextOrigin
    variant_origin: VariantOrigin
    variant_index: int = 1  # distinguishes several spellings in the same script
    variant_method: str = ""
    split: str = ""
    answer_text: str = ""  # empty when the source provides no gold answer
    manually_verified: bool = False

    def __post_init__(self) -> None:
        # Accept plain strings (e.g. from JSONL) and reject unknown values.
        object.__setattr__(self, "script_variant", ScriptVariant(self.script_variant))
        object.__setattr__(self, "variant_origin", VariantOrigin(self.variant_origin))
        object.__setattr__(
            self, "source_text_origin", SourceTextOrigin(self.source_text_origin)
        )
        _require_text(
            self,
            "query_id",
            "information_need_id",
            "query_text",
            "source_query_text",
            "relevant_doc_id",
            "source_dataset",
            "source_record_id",
        )
        if self.variant_index < 1:
            raise ValueError("variant_index must be at least 1")
        if self.variant_origin is VariantOrigin.ORIGINAL:
            if self.query_text != self.source_query_text:
                raise ValueError("an 'original' query must equal source_query_text")
        elif not self.variant_method.strip():
            raise ValueError("variant_method is required for non-original queries")


def validate_matched_queries(
    records: Iterable[QueryRecord],
    expected_variants: dict[ScriptVariant, int],
) -> None:
    """Raise ValueError unless every information need is fully and consistently paired.

    ``expected_variants`` gives the number of queries per script for each need, e.g.
    ``{URDU: 1, ROMAN_URDU: 3}``. They must be numbered 1..n by ``variant_index``.
    """
    expected = sorted(
        (script, index)
        for script, count in expected_variants.items()
        for index in range(1, count + 1)
    )
    groups: dict[str, list[QueryRecord]] = {}
    seen_ids: set[str] = set()
    for record in records:
        if record.query_id in seen_ids:
            raise ValueError(f"duplicate query_id: {record.query_id}")
        seen_ids.add(record.query_id)
        groups.setdefault(record.information_need_id, []).append(record)

    shared_fields = (
        "source_query_text",
        "relevant_doc_id",
        "answer_text",
        "source_dataset",
        "source_record_id",
        "source_text_origin",
        "split",
    )
    for need_id, group in groups.items():
        if sorted((r.script_variant, r.variant_index) for r in group) != expected:
            raise ValueError(f"{need_id}: query variants do not match {expected_variants}")
        for field in shared_fields:
            if len({getattr(r, field) for r in group}) != 1:
                raise ValueError(f"{need_id}: {field} differs between variants")
