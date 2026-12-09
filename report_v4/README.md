# Final report, version 4

A concise rewrite of version 3 with the same motivation, plus a correctness argument for packet loss. Six pages including references.

- Storyline: motivation (serial RTC stalls past half a chunk and limits freshness), problem, design (pipelining, server-held prefix, prefix check, independent streams, backpressure, consistency argument), setup, results (three regimes, why chunks must connect, ablation, how often loss breaks continuity), discussion and limitations.
- Figures: pages 1–4 of `figures_v3.pdf`. Page 5 (upload cancellation vs. backpressure) is summarized in the text.
- Tables: variants; live Serial-RTT vs. FreshRTC per run, with observation age (Table II); task success of all variants in every condition (Table III).
- Table II success, pairs and stalls come from `numbers.json`; observation ages are episode means of `exec_age_mean_ticks` in each run's `episodes.csv`, for the same 16 runs.
- Continuity numbers (Section VI-D) come from the Setup 1 live loss run `ablation7-netem-loss3`, using `requests.csv` and `server_requests.csv`.
- The discussion notes a known transport limitation: server-held prefixes chain the replies, so the downlink should deliver them in order; this version uses one stream per request in both directions.

`main.pdf` is not included; compile `main.tex` with `refs.bib` and `figures_v3.pdf` (for example on Overleaf).
