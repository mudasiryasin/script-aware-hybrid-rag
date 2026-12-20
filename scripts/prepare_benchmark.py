"""Download, validate and prepare the Experiment A benchmark.

Writes questions.jsonl and passages.jsonl to data/processed/experiment_a/ (not committed)
and a manifest of sources, checksums, licenses and counts to results/phase2/.
Raw files are left unchanged. Run from the repository root:

    python -m scripts.prepare_benchmark
"""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median

from src.data import benchmark
from src.utils import write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--processed-dir", type=Path, default=Path("data/processed/experiment_a")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("results/phase2/benchmark_manifest.json")
    )
    args = parser.parse_args()

    questions, passages = benchmark.load_benchmark(args.raw_dir)
    question_path = args.processed_dir / "questions.jsonl"
    passage_path = args.processed_dir / "passages.jsonl"
    write_jsonl(question_path, map(asdict, questions))
    write_jsonl(passage_path, map(asdict, passages))

    def passage_stats(language: str) -> dict:
        chosen = [p for p in passages if p.language == language]
        words = [len(p.text.split()) for p in chosen]
        return {
            "passages": len(chosen),
            "articles": len({p.title for p in chosen}),
            "words_min": min(words),
            "words_median": median(words),
            "words_max": max(words),
        }

    manifest = {
        "dataset": benchmark.DATASET,
        "revision": benchmark.REVISION,
        "raw_files": {
            name: {
                "url": f"{benchmark.BASE_URL}/{name}",
                "sha256": sha256,
                "license": benchmark.LICENSES[name],
            }
            for name, sha256 in benchmark.SOURCE_SHA256.items()
        },
        "processed_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (question_path, passage_path)
        },
        "questions_per_split": dict(sorted(Counter(q.split for q in questions).items())),
        "corpus": {language: passage_stats(language) for language in ("en", "ur")},
    }
    write_json(args.manifest, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
