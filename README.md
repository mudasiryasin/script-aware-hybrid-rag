# Script-Aware Multi-View Hybrid RAG for Urdu and Roman Urdu

A pilot study of cross-script retrieval robustness and evidence-grounded question answering.
MS Data Science term project.

> **Status: Phase 1 (setup and dataset feasibility).** There are no experimental results yet, and
> nothing here should be read as a claim that the proposed method improves performance.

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

This study builds on that work and investigates the combined effect of script-aware controlled query
views, sparse and dense hybrid retrieval, rank fusion and reranking; robustness to code-mixed
queries; and whether retrieval improvements carry through to evidence-grounded answers. Its
contribution is a controlled, ablated comparison, not a first demonstration of Roman-Urdu retrieval,
reranking or query transliteration. [data/README.md](data/README.md#literature-note) lists the overlap.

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

## Dataset status

Both sources have been checked for structure, but no processed benchmark has been built and no
code-mixed queries exist yet. The Experiment A queries are LLM-written and have had no native-speaker
review; UQA is machine-translated and repeats its passages in slightly different versions. Details,
licenses and the schema are in [data/README.md](data/README.md).

Reproduce the dataset audits (about 10 MB of downloads into `data/raw/`):

```powershell
python -m scripts.audit_retrieval_benchmark
python -m scripts.audit_uqa_passages
```

## Repository structure

```text
data/         dataset review and schema; raw/ (ignored by Git) and processed/
src/data/         benchmark record types and validation
src/retrieval/    retriever interface (no retriever implemented yet)
src/evaluation/   Recall@k, MRR@k, nDCG@k
scripts/      reproducible dataset audits
results/      dataset audit outputs (no experimental results yet)
figures/      generated figures (none yet)
paper/        plan for the LaTeX paper (not started)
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
