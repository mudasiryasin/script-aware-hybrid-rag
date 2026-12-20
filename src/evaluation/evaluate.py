"""Run a retriever over matched queries and aggregate the results by script variant."""

from collections.abc import Iterable, Sequence
from statistics import fmean, pstdev

from src.data.schemas import QueryRecord, ScriptVariant
from src.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank_at_k
from src.retrieval.interfaces import Retriever

METRICS = ("recall@5", "recall@10", "mrr@10", "ndcg@10")
ROMAN_GROUPS = ("roman_1", "roman_2", "roman_3")
SEARCH_DEPTH = 100
STORED_DEPTH = 10


def group_name(query: QueryRecord) -> str:
    if query.script_variant is ScriptVariant.ROMAN_URDU:
        return f"roman_{query.variant_index}"
    return query.script_variant.value


def evaluate_queries(retriever: Retriever, queries: Iterable[QueryRecord]) -> list[dict]:
    """Return one result record per query.

    ``gold_rank`` is the gold passage's rank within SEARCH_DEPTH results, or None.
    Only the first STORED_DEPTH results are kept.
    """
    records = []
    for query in queries:
        results = retriever.retrieve(query.query_text, SEARCH_DEPTH)
        ranking = [r.doc_id for r in results]
        gold = query.relevant_doc_id
        records.append(
            {
                "query_id": query.query_id,
                "information_need_id": query.information_need_id,
                "split": query.split,
                "variant": group_name(query),
                "query_text": query.query_text,
                "gold_passage_id": gold,
                "gold_rank": ranking.index(gold) + 1 if gold in ranking else None,
                "metrics": {
                    "recall@5": recall_at_k(ranking, {gold}, 5),
                    "recall@10": recall_at_k(ranking, {gold}, 10),
                    "mrr@10": reciprocal_rank_at_k(ranking, {gold}, 10),
                    "ndcg@10": ndcg_at_k(ranking, {gold: 1}, 10),
                },
                "results": [
                    {"rank": rank, "passage_id": r.doc_id, "score": r.score}
                    for rank, r in enumerate(results[:STORED_DEPTH], start=1)
                ],
            }
        )
    return records


def aggregate(records: Sequence[dict]) -> dict:
    """Average per script variant, treating the question as the unit of analysis.

    The Roman-Urdu mean first averages a question's three spellings, then averages over
    questions, so ``questions`` is never inflated by the number of spellings.
    """
    by_group: dict[str, dict[str, dict]] = {}
    for record in records:
        group = by_group.setdefault(record["variant"], {})
        if record["information_need_id"] in group:
            raise ValueError(f"duplicate record: {record['query_id']}")
        group[record["information_need_id"]] = record
    if set(by_group) != {"urdu", *ROMAN_GROUPS}:
        raise ValueError(f"unexpected variants: {sorted(by_group)}")
    needs = sorted(by_group["urdu"])
    if any(sorted(group) != needs for group in by_group.values()):
        raise ValueError("every variant must cover the same questions")

    def value(variant: str, need: str, metric: str) -> float:
        return by_group[variant][need]["metrics"][metric]

    variants = {
        variant: {m: fmean(value(variant, n, m) for n in needs) for m in METRICS}
        for variant in ("urdu", *ROMAN_GROUPS)
    }
    spellings = {
        m: [[value(v, n, m) for v in ROMAN_GROUPS] for n in needs] for m in METRICS
    }
    variants["roman_mean"] = {m: fmean(map(fmean, spellings[m])) for m in METRICS}

    def english_share(names: Sequence[str]) -> float | None:
        ids = [
            hit["passage_id"]
            for v in names
            for record in by_group[v].values()
            for hit in record["results"]
        ]
        return fmean(i.startswith("en-") for i in ids) if ids else None

    return {
        "questions": len(needs),
        "variants": variants,
        "roman_spelling_spread": {
            "range_of_spelling_means": {
                m: max(variants[v][m] for v in ROMAN_GROUPS)
                - min(variants[v][m] for v in ROMAN_GROUPS)
                for m in METRICS
            },
            "mean_within_question_std": {m: fmean(map(pstdev, spellings[m])) for m in METRICS},
            # Some spellings find the gold passage and others miss it.
            "share_of_questions_with_disagreement": {
                m: fmean(len(set(row)) > 1 for row in spellings[m])
                for m in ("recall@5", "recall@10")
            },
        },
        "diagnostics": {
            "queries_with_no_results": {
                v: sum(not r["results"] for r in by_group[v].values())
                for v in ("urdu", *ROMAN_GROUPS)
            },
            "english_share_of_top_10": {
                "urdu": english_share(["urdu"]),
                "roman": english_share(ROMAN_GROUPS),
            },
        },
    }
