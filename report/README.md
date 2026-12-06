# Final report

- `main.tex`: the paper (IEEE conference format, `IEEEtran`, two columns), `refs.bib`: references.
- `figures/`: all figures, generated from the runs in this repository by `make_figures.py`
  (run from the repository root: `python report/make_figures.py`); `figures/numbers.json` holds every
  number the figures and tables use.
- `main.pdf`: compiled copy.

Compile with any TeX distribution (`pdflatex main && bibtex main && pdflatex main && pdflatex main`),
Overleaf (upload the folder), or Tectonic (`tectonic -X compile main.tex`).

Before submitting, check the bibliography entries (arXiv numbers and author lists were written from memory)
and the course/affiliation line under the title.
