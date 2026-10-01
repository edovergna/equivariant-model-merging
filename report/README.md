# Overleaf report package

Upload all contents of this folder to a new Overleaf project, or upload the
prepared ZIP directly. Set `experiment_report.tex` as the main document if
Overleaf does not detect it automatically.

The package is self-contained:

- `experiment_report.tex` is the report source.
- `references.bib` contains the bibliography.
- `figures/` contains every image referenced by the source.
- `data/` contains the CSV and JSON artifacts behind the reported numbers.

Overleaf's standard pdfLaTeX + BibTeX build should compile the document. A local
PDF is not included because this workspace does not have a LaTeX engine.
