"""Check the integrity of masoodd/roman-urdu-retrieval-queries.

Covers structure only (counts, ids, gold labels, splits). It cannot judge whether the
Roman-Urdu spellings are natural; that needs a native speaker.

Inputs are checksum-verified and only read. Run from the repository root:

    python -m scripts.audit_retrieval_benchmark
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.utils import fetch_verified, write_json

REVISION = "5dc2f79e459c0783fa2b16eb2080717df6cd3e5b"
BASE_URL = (
    f"https://huggingface.co/datasets/masoodd/roman-urdu-retrieval-queries/resolve/{REVISION}"
)
SHA256 = {
    "queries.jsonl": "a87675de1657d000177e040d417fc133228166b60c0a1b3754c84cfc86193548",
    "corpus.jsonl": "df0b50283b857f2da64383d49c429f90b8e492de1fdc823a3392159ab39dbca8",
}
ROMAN_FIELDS = ("roman_1", "roman_2", "roman_3")
TEXT_FIELDS = ("urdu", "english", *ROMAN_FIELDS)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def audit(queries: list[dict], corpus: list[dict]) -> dict:
    language = {doc["id"]: doc["lang"] for doc in corpus}
    gold = {
        split: {q["gold_id"] for q in queries if q["split"] == split}
        for split in ("dev", "test")
    }
    return {
        "queries": len(queries),
        "distinct_query_ids": len({q["id"] for q in queries}),
        "queries_per_split": dict(sorted(Counter(q["split"] for q in queries).items())),
        "passages": len(corpus),
        "distinct_passage_ids": len(language),
        "distinct_passage_texts": len({doc["text"] for doc in corpus}),
        "passages_per_language": dict(sorted(Counter(language.values()).items())),
        "distinct_gold_passages": len({q["gold_id"] for q in queries}),
        "gold_ids_missing_from_corpus": sum(q["gold_id"] not in language for q in queries),
        "gold_passages_not_urdu": sum(language.get(q["gold_id"]) != "ur" for q in queries),
        "gold_passages_shared_by_dev_and_test": len(gold["dev"] & gold["test"]),
        "queries_with_an_empty_text_field": sum(
            any(not q[field].strip() for field in TEXT_FIELDS) for q in queries
        ),
        "queries_with_three_distinct_roman_spellings": sum(
            len({q[field].lower() for field in ROMAN_FIELDS}) == 3 for q in queries
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/audit_retrieval_benchmark.json")
    )
    args = parser.parse_args()

    queries, corpus = (
        read_jsonl(
            fetch_verified(
                f"{BASE_URL}/{name}", args.raw_dir / f"roman_urdu_{name}", SHA256[name]
            )
        )
        for name in ("queries.jsonl", "corpus.jsonl")
    )
    report = {
        "inputs": {"url": BASE_URL, "sha256": SHA256},
        "measured": audit(queries, corpus),
    }
    write_json(args.output, report)
    print(json.dumps(report["measured"], indent=2))


if __name__ == "__main__":
    main()
