# Data

**Status:** no source dataset is committed. The Experiment A benchmark is rebuilt by
`scripts/prepare_benchmark.py`; Experiment B has not been built. This file records the feasibility
review (December 2026), the two-dataset design and the schema.

## Split protocol

- `dev` (100 questions) is for development, tuning and diagnostics.
- `test` (200 questions) is **locked** until the architecture is frozen, then run once. It must not
  influence preprocessing, retrieval parameters, fusion constants, query transformations, reranking
  depth or model choice.
- `scripts.run_baselines` uses `dev` by default and refuses `test` unless `--unlock-final-test` is
  also given.
- The structural checks read both splits, but no retriever has been run on `test` queries here.
- **Disclosure:** before building our baselines we read the preprint, which reports its own systems'
  scores on this `test` split. Those published numbers are public knowledge we cannot unsee. The dense
  model was chosen for its size, and BM25 uses default parameters.

## Design

| Experiment | Dataset | Why |
| --- | --- | --- |
| A. Retrieval robustness | `masoodd/roman-urdu-retrieval-queries` | Matched Urdu and Roman-Urdu queries with gold passages already exist |
| B. End-to-end RAG (later) | Controlled subset of UQA | Has questions, contexts and gold answers |

## Experiment A: Roman Urdu Retrieval Queries

[Dataset](https://huggingface.co/datasets/masoodd/roman-urdu-retrieval-queries) ·
[code](https://github.com/masooddahmedd/roman-urdu-retrieval) ·
[preprint](https://doi.org/10.5281/zenodo.24384589). A public 2026 resource by Masood Ahmed. The
accompanying paper is a Zenodo **preprint**; we found no evidence of peer review.

**Contents.** 300 questions (100 dev, 200 test), each with an Urdu query, an English query, three
Roman-Urdu spellings and the id of one gold Urdu passage. The corpus has 3,674 Wikipedia passages:
1,674 Urdu and 2,000 English.

**Licenses.** Queries: CC BY 4.0. Passage corpus: CC BY-SA 4.0 (Wikipedia contributors). Code: MIT.

**Verified here** by `scripts/audit_retrieval_benchmark.py`: the counts above; all ids unique; every
gold id exists and is an Urdu passage; no gold passage is shared by dev and test; no empty query; all
300 questions have three different Roman spellings. The audit does not assess language quality.

**Limitations stated by the authors:**

- All questions and spellings were written by GPT-4o. They are **not** naturally occurring human
  Roman Urdu.
- **No native speaker has reviewed them.** An AI review of 50 questions flagged 8, mostly spelling
  slips. The flagged questions remain in the query file.
- A few questions are time-sensitive or oddly worded; one is ungrammatical.
- There is one gold passage per question, although others may also answer it.
- The text is Wikipedia only; chat and social-media Roman Urdu is likely harder.
- English passages act as distractors and account for part of the reported Roman-Urdu drop.
- With 200 test questions, differences of a few points should not be read as a ranking.

**Preparation.** `scripts/prepare_benchmark.py` downloads the two source files at a pinned revision,
verifies their SHA-256, validates them and writes `questions.jsonl` and `passages.jsonl` to
`data/processed/experiment_a/`. Text is copied unchanged; only field names differ. Sources, checksums,
licenses and counts are in `results/phase2/benchmark_manifest.json`.

**Consequences for our design:**

- **Ceiling.** The authors report Recall@5 of 98.5% for BM25 on Urdu-script queries and about 96%
  for their best hybrid on Roman Urdu. Little room is left for a reranker to show a gain on
  Recall@5, so rank-sensitive metrics (MRR@10, nDCG@10) and paired tests matter. A null result is
  possible and will be reported.
- **Dev/test discipline.** Every choice (fusion constant, view generator, models) is made on dev
  only; test is used for the final comparison.
- **Corpus setting.** All systems search the full mixed pool of Urdu and English passages, using the
  passage text without its title. This was fixed before any run.
- **No gold answers**, so this dataset cannot support Experiment B.
- **No code-mixed queries.** A code-mixed subset is future work and will be labelled as ours.
- **View leakage.** The benchmark's own Urdu query must never be used as the "alternate view" of a
  Roman-Urdu query; views must be produced from the input query alone.

## Experiment B: UQA

[UQA](https://huggingface.co/datasets/uqa/UQA) is SQuAD 2.0 machine-translated into Urdu
([Arif et al., 2024](https://aclanthology.org/2024.lrec-main.1497/)). 124,745 train and 16,824
validation rows, 33 MB. The card states CC BY 4.0; SQuAD 2.0 is distributed under CC BY-SA 4.0, so
share-alike terms should be assumed to apply to anything we redistribute.

### Near-duplicate contexts

The validation split contains many slightly different Urdu versions of the same paragraph, so a
distinct context string is not a distinct passage.

**Method** (`scripts/audit_uqa_passages.py`; pinned, checksum-verified inputs). UQA keeps SQuAD's
question ids. The script maps each id in the official SQuAD 2.0 dev file to its paragraph, joins UQA
rows on that id, and counts context strings per paragraph. Output:
`results/audit_uqa_passages.json`.

**Measured:**

- 16,824 rows hold 10,190 distinct context strings.
- Every row matches a SQuAD question, and the rows trace back to 1,204 SQuAD paragraphs.
- Each paragraph has 2 to 24 context versions (mean 8.46).
- No context string is linked to more than one paragraph, and article titles map one-to-one.

**What this does and does not show.** 1,204 is the number of *English SQuAD paragraphs* that the
validation rows trace back to. It is not a claim that UQA offers 1,204 clean, interchangeable Urdu
passages: the versions differ in wording, and choosing one can lose an answer. Taking the version of
each paragraph that contains most gold answers keeps the answer for 5,214 of 5,811 answerable
questions. The train split was not audited.

**For later construction:** use one documented canonical version per paragraph; deduplicate questions
by id; sample only questions whose answer occurs in the canonical passage; drop questions that make
no sense without their passage; check each model for SQuAD training overlap. Source files are never
modified; derived data goes to `data/processed/`.

## Other resources reviewed

All were reachable without authentication. Sizes come from cards, file listings or papers.

| Resource | Content and size | Retrieval labels | Stated license | Role |
| --- | --- | --- | --- | --- |
| [Urdu MS MARCO](https://huggingface.co/datasets/Mavkif/urdu-msmarco-dataset) | Machine-translated; 8.8M passages, 5.2 GB collection, about 50 GB of triples | Not in the repository; needs the original MS MARCO qrels | Card: Apache-2.0. Upstream: non-commercial research only | Too large |
| [Roman-Urdu MS MARCO](https://huggingface.co/datasets/Mavkif/roman-urdu-msmarco-dataset) | Machine-transliterated; 3.1 GB collection | As above | None stated; same upstream terms | Related work |
| [ERUPD](https://github.com/bose9999/ERUPD-dataset) | About 65,000 released English / Roman-Urdu pairs (75,146 in the paper); LLM-generated and WhatsApp text; 17 MB | None | CC BY 4.0 | Spelling and code-mixing reference |
| [LEGAL-UQA](https://huggingface.co/datasets/nlp-anonymous-researcher/LEGAL-UQA) | 619 English/Urdu questions on the Constitution of Pakistan; GPT-4-assisted; 0.7 MB | Question → context | GitHub: MIT. Card: none stated | Optional transfer test |
| [Belebele](https://huggingface.co/datasets/facebook/belebele) | Per the preprint above: 900 questions over 488 passages, with Roman Urdu produced by human annotators helped by a transliteration tool, and worded differently from the Urdu | Question → passage | CC BY-SA 4.0 | Possible external check; not examined here |
| [Wiki-UQA](https://huggingface.co/datasets/uqa/Wiki-UQA) | 210 Urdu questions, all from one article | Question → passage | None stated | Too narrow |

## Literature note

Two works overlap with the original proposal. The paper must cite both and state what we add.

1. **Butt, Varanasi and Neumann (2025)**, [*Roman Urdu as a Low-Resource Language: Building the First
   IR Dataset and Baseline*](https://aclanthology.org/2025.lowresnlp-1.9/), First Workshop on
   Advancing NLP for Low-Resource Languages, pp. 82–87. Published in workshop proceedings. Builds
   the Roman-Urdu MS MARCO above by translation and transliteration, then reranks BM25 candidates
   with a fine-tuned mT5 reranker. Both its queries and its passages are Roman Urdu, so it does not
   test the script mismatch studied here.
2. **Ahmed (2026)**, *Roman Urdu Breaks Dense Retrieval*, the preprint and benchmark used in
   Experiment A. Roman-Urdu queries search Urdu-script passages. It already evaluates BM25, dense
   retrievers, query transliteration, and a hybrid that fuses the original query, the transliterated
   query and BM25 by rank.

**Overlap with our systems.** Ahmed (2026) covers the ground of S1 and S2, and its hybrid is close to
S4. These systems are therefore replications or near-replications, not new methods. Reranking for
Roman Urdu is not new either (Butt et al., 2025). Reading both papers, we did not find: single-view
hybrid fusion (S3) as a separate control; reranking on top of multi-view fusion when Roman-Urdu
queries search Urdu-script passages (S5); a separate code-mixed query set; or the effect on
generated answers. This is based on two papers, not a full literature search.

**To read before the paper:** Chari et al. (SIGIR 2025), *Lost in Transliteration*, which the
preprint cites as showing that a multilingual reranker collapses on romanized Chinese and Russian
queries. This is a direct risk for S5: the query text given to the reranker must be a deliberate,
documented choice.

## Schema

Implemented in `src/data/schemas.py`. Files will be UTF-8 JSONL.

### `QueryRecord`: one row per query variant

| Field | Meaning |
| --- | --- |
| `query_id` | Unique id of this query |
| `information_need_id` | Shared by the matched variants; the unit for paired tests |
| `script_variant` | `urdu`, `roman_urdu` or `code_mixed` |
| `variant_index` | Number of the spelling within its script (1 to 3 for Roman Urdu in Experiment A) |
| `query_text` | Text given to the retriever |
| `source_query_text` | Unmodified Urdu question from the source dataset |
| `relevant_doc_id` | Gold passage (`DocumentRecord.doc_id`) |
| `answer_text` | Gold answer; empty when the source has none (Experiment A) |
| `split` | `dev` or `test`, as given by the source |
| `source_dataset` | Dataset name and revision |
| `source_record_id` | Row id in the source dataset |
| `source_text_origin` | How the source question was made: `human_written`, `machine_translated`, `llm_generated` or `undocumented` |
| `variant_origin` | How this text was made from the source question: `original`, `transliterated`, `generated` or `manually_edited` |
| `variant_method` | Tool, model or dataset author responsible; required unless `original` |
| `manually_verified` | True only after a person has checked this exact text |

`original` means "identical to the source question", not "written by a person".

| Dataset | Query | `source_text_origin` | `variant_origin` |
| --- | --- | --- | --- |
| Experiment A | Urdu | `llm_generated` | `original` |
| Experiment A | Roman Urdu | `llm_generated` | `generated` (GPT-4o, by the dataset author) |
| Experiment B | Urdu | `machine_translated` | `original` |

The prepared `questions.jsonl` keeps one row per question with all source query forms, including
English. `to_query_records` expands it into `QueryRecord`s for evaluation. English queries are not part
of the S1–S5 comparison.

### `DocumentRecord`: one row per passage

`doc_id`, `text`, `source_dataset`, `title`, `language`.

### Pairing and aggregation

`validate_matched_queries` takes the expected number of queries per script (Experiment A: one Urdu,
three Roman Urdu) and checks that every information need has exactly those, with the same gold
passage, answer, split and source.

The three Roman spellings of a question are not independent observations. Aggregated Roman-Urdu
scores average the spellings within each question first, and significance tests use the question as
the unit.
