# Final report, version 3 (current)

Updated report incorporating the three live 7-method ablation runs on commit `3f16863` (`ablation7-dorm`, `ablation7-netem-delay30`, `ablation7-netem-loss3`), restructured prose and tables, and redrawn figures.

- `main.tex`: the paper (IEEEtran). Figures are pages of `figures_v3.pdf` (page N = Fig. N).
- `refs.bib`: references (each entry verified against published sources).
- `standalone_figure_generator.py`: writes `figures_v3.pdf` (requires only `matplotlib`).
- `numbers.json`: exact metrics recomputed from `runs/final/`.
- `main.pdf`: compiled copy (8 pages, zero overfull warnings).

Build, in this folder:

```sh
python standalone_figure_generator.py
tectonic -X compile main.tex      # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```
