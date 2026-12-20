"""Evaluate one baseline (S1 BM25 or S2 dense) on the development split.

The test split is locked: it needs both --split test and --unlock-final-test, and must only
be run once the architecture is frozen. Run from the repository root:

    python -m scripts.run_baselines bm25
    python -m scripts.run_baselines dense
"""

import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path

from src.data import benchmark
from src.evaluation.evaluate import METRICS, SEARCH_DEPTH, aggregate, evaluate_queries
from src.retrieval.bm25 import BM25Retriever
from src.utils import write_json, write_jsonl


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("system", choices=["bm25", "dense"])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--unlock-final-test", action="store_true")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase2"))
    return parser.parse_args(argv)


def build(system: str, passages: list, cache_dir: Path):
    """Return the retriever and a description of its configuration."""
    if system == "bm25":
        retriever = BM25Retriever(passages)
        return retriever, {
            "system": "S1",
            "k1": retriever.k1,
            "b": retriever.b,
            "idf": "ln(1 + (N - df + 0.5) / (df + 0.5))",
            "tokenizer": "Unicode NFC, lowercase, runs of word characters and Arabic marks",
            "zero_score_documents": "not returned",
        }
    from src.retrieval.dense import DenseRetriever, E5Encoder

    encoder = E5Encoder(cache_dir / "huggingface")
    retriever = DenseRetriever(encoder, passages, cache_dir / "embeddings")
    return retriever, {
        "system": "S2",
        **encoder.config,
        "truncated_passages": encoder.count_truncated_passages([p.text for p in passages]),
        "search": "exact, over all passages",
        "library_versions": {
            name: version(name) for name in ("sentence-transformers", "torch", "transformers")
        },
    }


def write_summary(output_dir: Path, split: str) -> None:
    """Rebuild the CSV from whichever metric files exist for this split."""
    with (output_dir / f"summary_{split}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["system", "variant", "questions", *METRICS])
        for system in ("bm25", "dense"):
            path = output_dir / f"{system}_{split}_metrics.json"
            if path.exists():
                report = json.loads(path.read_text(encoding="utf-8"))["results"]
                for variant, scores in report["variants"].items():
                    values = [f"{scores[m]:.4f}" for m in METRICS]
                    writer.writerow([system, variant, report["questions"], *values])


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    questions, passages = benchmark.load_benchmark(args.raw_dir)
    selected = benchmark.select_split(
        questions, args.split, unlock_test=args.unlock_final_test
    )
    queries = [record for q in selected for record in benchmark.to_query_records(q)]
    retriever, config = build(args.system, passages, args.cache_dir)

    records = evaluate_queries(retriever, queries)
    results = aggregate(records)
    stem = f"{args.system}_{args.split}"
    write_jsonl(args.output_dir / f"{stem}_rankings.jsonl", records)
    write_json(
        args.output_dir / f"{stem}_metrics.json",
        {
            "split": args.split,
            "dataset": f"{benchmark.DATASET}@{benchmark.REVISION}",
            "corpus_scope": "all passages, Urdu and English, text field only",
            "corpus_size": len(passages),
            "search_depth": SEARCH_DEPTH,
            "tie_rule": "equal scores are ordered by ascending passage id",
            "python": platform.python_version(),
            "config": config,
            "results": results,
        },
    )
    write_summary(args.output_dir, args.split)
    print(json.dumps({"config": config, "results": results}, indent=2))


if __name__ == "__main__":
    main()
