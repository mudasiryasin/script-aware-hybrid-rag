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

from src.data.benchmark import BASE_URL, SOURCE_SHA256, fetch_raw, read_jsonl
from src.utils import write_json

ROMAN_FIELDS = ("roman_1", "roman_2", "roman_3")
TEXT_FIELDS = ("urdu", "english", *ROMAN_FIELDS)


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

    paths = fetch_raw(args.raw_dir)
    report = {
        "inputs": {"url": BASE_URL, "sha256": SOURCE_SHA256},
        "measured": audit(
            read_jsonl(paths["queries.jsonl"]), read_jsonl(paths["corpus.jsonl"])
        ),
    }
    write_json(args.output, report)
    print(json.dumps(report["measured"], indent=2))


if __name__ == "__main__":
    main()
