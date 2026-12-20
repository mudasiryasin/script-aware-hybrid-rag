"""Count the distinct underlying passages in the UQA validation split.

UQA is a translation of SQuAD 2.0 that keeps SQuAD's question ids, so each UQA row can be
traced to the English paragraph its question belongs to:

1. Map every question id in the official SQuAD 2.0 dev file to its paragraph.
2. Look up each UQA validation row by its id.
3. Count UQA context strings per paragraph, and check that no context string is linked to
   more than one paragraph and that the article titles agree one-to-one.
4. For each paragraph, find the context version containing the most gold answers.

Inputs are checksum-verified and only read. Run from the repository root:

    python -m scripts.audit_uqa_passages
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils import fetch_verified, write_json

UQA_REVISION = "92455d5936280a83aa750edb12753f4a95488b7c"
UQA_URL = (
    f"https://huggingface.co/datasets/uqa/UQA/resolve/{UQA_REVISION}"
    "/data/validation-00000-of-00001-cf8a6960dcbb53ee.parquet"
)
UQA_SHA256 = "2aa44e03937dc60ce104c503328f9006accce1342966e6359cdb8a62585b0f67"
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SQUAD_SHA256 = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"


def load_squad_index(path: Path) -> pd.DataFrame:
    """One row per SQuAD question: id, paragraph number, article title."""
    rows = []
    paragraph_no = 0
    for article in json.loads(path.read_text(encoding="utf-8"))["data"]:
        for paragraph in article["paragraphs"]:
            for question in paragraph["qas"]:
                rows.append((question["id"], paragraph_no, article["title"]))
            paragraph_no += 1
    return pd.DataFrame(rows, columns=["id", "paragraph", "squad_title"])


def count_covered(group: pd.DataFrame, context: str) -> int:
    """Number of questions with at least one gold answer inside ``context``."""
    return group.loc[[a in context for a in group["answer"]], "id"].nunique()


def audit(uqa: pd.DataFrame, squad: pd.DataFrame) -> dict:
    # validate= fails if a SQuAD question id were ever ambiguous.
    rows = uqa.merge(squad, on="id", how="left", validate="many_to_one")
    versions = rows.groupby("paragraph")["context"].nunique()
    answerable = rows[~rows["is_impossible"]]
    covered = sum(
        max(count_covered(group, context) for context in group["context"].unique())
        for _, group in answerable.groupby("paragraph")
    )
    titles = rows[["title", "squad_title"]].drop_duplicates()
    return {
        "squad_dev_paragraphs": int(squad["paragraph"].nunique()),
        "squad_dev_questions": len(squad),
        "uqa_rows": len(uqa),
        "uqa_rows_without_squad_match": int(rows["paragraph"].isna().sum()),
        "uqa_distinct_question_ids": int(uqa["id"].nunique()),
        "uqa_distinct_context_strings": int(uqa["context"].nunique()),
        "squad_paragraphs_represented_in_uqa": int(rows["paragraph"].nunique()),
        "context_strings_linked_to_several_paragraphs": int(
            (rows.groupby("context")["paragraph"].nunique() > 1).sum()
        ),
        "titles_map_one_to_one": bool(
            titles["title"].is_unique and titles["squad_title"].is_unique
        ),
        "context_versions_per_paragraph": {
            "min": int(versions.min()),
            "median": float(versions.median()),
            "mean": round(float(versions.mean()), 2),
            "max": int(versions.max()),
        },
        "answerable_distinct_question_ids": int(answerable["id"].nunique()),
        "answerable_ids_with_answer_in_best_version": int(covered),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/audit_uqa_passages.json")
    )
    args = parser.parse_args()

    uqa_path = fetch_verified(UQA_URL, args.raw_dir / "uqa_validation.parquet", UQA_SHA256)
    squad_path = fetch_verified(SQUAD_URL, args.raw_dir / "squad_dev_v2.json", SQUAD_SHA256)
    report = {
        "inputs": {
            "uqa": {"url": UQA_URL, "sha256": UQA_SHA256},
            "squad": {"url": SQUAD_URL, "sha256": SQUAD_SHA256},
        },
        "measured": audit(pd.read_parquet(uqa_path), load_squad_index(squad_path)),
    }
    write_json(args.output, report)
    print(json.dumps(report["measured"], indent=2))


if __name__ == "__main__":
    main()
