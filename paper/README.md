# Paper

- `main.tex`, `references.bib`: source of the pilot-study paper.
- `generated/`: results table and numbers written by `scripts/report_pilot.py`. Do not edit by hand.
- `main.pdf`: compiled paper; the submission copy is `mudasir_msds26010.pdf` in the repository root.

Build with `latexmk -pdf main.tex`. The paper reports only the BM25 development experiment. The
hybrid RAG system is described as future work.
