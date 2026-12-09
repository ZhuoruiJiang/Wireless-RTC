# Final report, version 4 (draft)

A concise rewrite of version 3 with the same motivation and numbers, plus a correctness argument for packet loss (target: at most 5 pages before the appendix).

- Storyline: motivation (serial RTC stalls past half a chunk and limits freshness), problem, design (pipelining, server-held prefix, prefix check, correctness, independent streams, backpressure), setup, results (three regimes, why chunks must connect, ablation, how often loss breaks continuity), limitations.
- Figures: pages 1–4 of `figures_v3.pdf`. Page 5 (upload cancellation vs. backpressure) is summarized in the text.
- Tables: variants, live Serial-RTT vs. FreshRTC summary, and the full ablation table in the appendix.
- Correctness numbers come from the Setup 1 live loss run `ablation7-netem-loss3`.

`main.pdf` is not included until this version is compiled (Overleaf: upload `main.tex`, `refs.bib`, `figures_v3.pdf`).
