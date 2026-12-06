# Final report, version 2 (current)

A rewritten version of `report/` with redrawn figures. The content and numbers are the same as in
`report/`; the figures embed their numbers from `report/figures/numbers.json`, so they do not need the raw runs.

- `main.tex`: the paper (IEEEtran). Figures are pages of `figures_v2.pdf` (page N = Fig. N).
- `refs.bib`: references (each entry checked online, 2026-12-06).
- `standalone_figure_generator.py`: writes `figures_v2.pdf` (needs only matplotlib).
- `main.pdf`: compiled copy.

Build, in this folder:

```
python standalone_figure_generator.py
tectonic -X compile main.tex      # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`report/` keeps the previous version and `make_figures.py`, which recomputes every number from the raw
runs in `runs/final/` into `report/figures/numbers.json`.
