# Script-Aware Hybrid Retrieval-Augmented Generation for Evidence-Grounded Question Answering in Urdu and Roman Urdu: A Pilot Study

MS Data Science term project by Mudasir Yasin. Paper: [mudasir_msds26010.pdf](mudasir_msds26010.pdf).

> **Status: Pilot term-project implementation complete.** The empirical part covers one system, a BM25
> baseline (S1), on the development split. Dense retrieval, fusion, multi-view queries, reranking and
> answer generation are proposed extensions with no results, and no improvement is claimed for them.

### Implemented

- Benchmark download, verification and preparation, plus dataset audits
- BM25 baseline (S1)
- Recall@k, MRR@k and nDCG@k, with aggregation over matched spellings
- Development-split experiment
- Error analysis of lexical Roman-Urdu failures

### Planned / future

- Multilingual dense retrieval (S2). Code exists in `src/retrieval/dense.py` and is tested with a toy
  encoder, but it has **not been evaluated**
- Rank fusion (S3), multi-view queries (S4) and reranking (S5)
- Code-mixed queries
- Evidence-grounded answer generation on UQA

## Evaluation protocol

- `dev` (100 questions) is for development, tuning and diagnostics.
- `test` (200 questions) is **locked** until the architecture is frozen, then run once. It must not
  influence preprocessing, retrieval parameters, fusion constants, query transformations, reranking
  depth or model choice.
- `scripts.run_baselines` uses `dev` by default and refuses `test` unless `--unlock-final-test` is
  also given.

## Research problem

The same information need can be typed in Urdu script, in Roman Urdu, or as Urdu-English code-mixed
text. Roman Urdu has no standard spelling and often switches into English, so a query may share few
or no tokens with the Urdu passage that answers it. A RAG system that retrieves the wrong passage
cannot give a grounded answer.

## Research gap

Roman-Urdu retrieval is not a new topic. Butt et al. (2025) built a Roman-Urdu IR dataset and a
neural reranking baseline, and a 2026 preprint and benchmark by Ahmed measured how far BM25 and dense retrieval fall
when Urdu questions are typed in Roman Urdu. That preprint also found that transliterating the query
back to Urdu script, alone or in a rank-fused hybrid, recovers most of the loss.

Prior work therefore already includes Roman-Urdu BM25 and neural retrieval, transliteration-based
retrieval, hybrid rank fusion, and reranking. Introducing hybrid retrieval or reranking is **not**
our contribution. The study instead investigates:

- controlled cross-script robustness, using matched queries;
- robustness to code-mixed queries (later);
- the effect of each component, through ablations;
- ranking quality beyond Recall@5;
- whether retrieval improvements carry through to evidence-grounded answers (later).

No novelty is claimed before these experiments are complete. [data/README.md](data/README.md#literature-note) lists the overlap.

## Hypothesis

Searching with controlled alternate script views of a query, and combining sparse and dense
retrieval, will reduce failures caused by script mismatch and spelling variation. This is untested
here; the preprint above reports supporting evidence for part of it.

## Research questions

- **RQ1:** Does multi-view script-aware retrieval improve Recall@k and nDCG over single-view
  retrieval for Urdu, Roman-Urdu and code-mixed queries?
- **RQ2:** Does combining sparse and dense retrieval reduce spelling- and script-induced failures
  more effectively than either retriever alone?
- **RQ3:** How strongly do retrieval improvements translate into more correct, faithful and
  well-cited generated answers?

## Proposed architecture

```text
User query
  → controlled normalization / alternate script views
  → BM25 sparse retrieval + multilingual dense retrieval
  → rank fusion
  → multilingual reranking
  → evidence-grounded generation
  → citations / abstention
```

Retrieval is evaluated on its own before any claim is made about generated answers.

## Planned experiments

### Experiment A: retrieval robustness

Primary benchmark: [`masoodd/roman-urdu-retrieval-queries`](https://huggingface.co/datasets/masoodd/roman-urdu-retrieval-queries),
300 LLM-written questions, each in Urdu script and three Roman-Urdu spellings, with gold passages.

| System | Query | Retrieval | Reranker |
| --- | --- | --- | --- |
| S1 | Original | BM25 | No |
| S2 | Original | Multilingual dense | No |
| S3 | Original | BM25 + dense + rank fusion | No |
| S4 | Multi-view | BM25 + dense + rank fusion | No |
| S5 | Multi-view | BM25 + dense + rank fusion | Yes |

Metrics: Recall@5, Recall@10, MRR@10 and nDCG@10, reported for Urdu script, each Roman-Urdu spelling
where useful, aggregated Roman Urdu, a future code-mixed subset, and overall where statistically
meaningful.

### Experiment B: end-to-end RAG (future work)

A controlled UQA subset, comparing baseline and proposed retrieval with the **same** fixed generator.
Candidate measures: answer exact match, token F1, citation/evidence support, faithfulness,
abstention, and a small manually reviewed sample.

## Pilot results

BM25 on the 100 `dev` questions, searching all 3,674 Urdu and English passages. These are development
results, not final test results.

<!-- pilot-results:start -->
| Query variant | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- |
| Urdu script | 1.000 | 1.000 | 0.965 | 0.974 |
| Roman Urdu, spelling 1 | 0.020 | 0.030 | 0.006 | 0.012 |
| Roman Urdu, spelling 2 | 0.020 | 0.030 | 0.006 | 0.012 |
| Roman Urdu, spelling 3 | 0.020 | 0.030 | 0.006 | 0.012 |
| Roman Urdu, mean of spellings | 0.020 | 0.030 | 0.006 | 0.012 |
<!-- pilot-results:end -->

The questions were generated from their gold passages, which inflates word overlap, so the Urdu
scores do not represent Urdu question answering in general.

## Reproduce pilot experiment

After [setup](#setup), from the repository root:

```powershell
python -m scripts.prepare_benchmark     # about 3 MB download into data/raw/
python -m scripts.run_baselines bm25    # development split by default
python -m scripts.report_pilot          # error analysis, paper numbers, table above
python -m pytest
cd paper; latexmk -pdf main.tex         # needs a LaTeX installation
```

## Dataset status

The Experiment A benchmark is downloaded, validated and prepared by script. UQA has only been
audited, and no code-mixed queries exist yet. The Experiment A queries are LLM-written and have had no native-speaker
review; UQA is machine-translated and repeats its passages in slightly different versions. Details,
licenses and the schema are in [data/README.md](data/README.md).

Reproduce the dataset audits (about 10 MB of downloads into `data/raw/`):

```powershell
python -m scripts.audit_retrieval_benchmark
python -m scripts.audit_uqa_passages
```

## Repository structure

```text
data/         dataset review and schema; raw/ and processed/ are ignored by Git
src/data/         benchmark loading, validation, split lock and record types
src/retrieval/    BM25 (S1); dense retriever (S2, not evaluated)
src/evaluation/   metrics, per-query evaluation and aggregation
scripts/      dataset audits, benchmark preparation, baseline runner, reporting
results/      dataset audits; phase2/ holds development results
figures/      generated figures (none yet)
paper/        LaTeX source and compiled paper
tests/        unit tests on toy data
```

## Setup

Developed with Python 3.13. On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
```

On Linux or macOS, activate with `source .venv/bin/activate`. No API key or account is needed.

## Research Integrity and Reproducibility

- Dataset origins are never fabricated; every source is named with its revision and license.
- Generated or transliterated queries are labelled as such and never presented as human-written.
- Machine-translated source text is labelled as machine-translated.
- Experimental results are never fabricated, and only computed metrics are reported.
- Gold relevance labels are not changed without documentation.
- Planned work is not described as completed work.
- Failed experiments and negative results are reported.
- Seeds, model names and dataset revisions are recorded with each result.
