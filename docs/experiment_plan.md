# Final experiment plan (parallel)

**Update 2026-12-06 (late):** the simulator matches live runs without random loss but is too
optimistic under loss (`docs/sim_alignment.md`). Simulated ablations are therefore run only
without loss (`configs/isr_ablation_kstress.json`: RTC, SEQ, OR, OR_sp, FIS, FIS_compat,
FIS_sp on the strong trace, +15/+30/+45 ms and the live dorm trace); results under loss come
from live runs (L0, L4). K-pi0 (simulated and live, L5) and the separate loss1 run (L3, covered
by L4) are dropped; the pi0 mapping in section 1 stays as discussion. Simulations run on a
separate cloud instance so they do not disturb live runs on the laptop.

Status: 2026-12-06. Two tracks run at the same time:

- **Track S (simulator, this session):** make the packet-trace simulator match the live
  system, then run every ablation and sweep in the simulator, many cells in parallel.
- **Track L (live, the experiment session on our Linode server):** collect live data that
  (a) checks the method on real links and (b) gives the simulator traces to align against.
  Every live run already records a packet trace of its own traffic
  (`packet_trace/packets_{up,down}.csv`), so each live session is also alignment data.

The method under test is FIS_sp (`docs/fis_server_prefix.md`): freshness-first streams,
adaptive window, server-held prefix, compatible adoption, early backup. Baseline: seq_s1.

## 1. Two Kinetix configurations, and how they map to a pi0-scale robot

Kinetix physics advances exactly one step per control tick, whatever the tick lasts in
wall-clock time. The network therefore acts on the task only through *how many ticks* a
delay costs, i.e. through the ratio delay / chunk duration. Choosing the tick period T so
that a chunk lasts as long as a pi0 chunk makes every wall-clock delay the same fraction of
the chunk in both systems.

| | pi0 / pi0.5 robot (RTC paper) | **K-pi0** (matched) | K-stress (current runs) |
|---|---|---|---|
| Control period | 20 ms (50 Hz) | **T = 125 ms** | T = 20 ms |
| Chunk H | 50 steps | 8 ticks | 8 ticks |
| Chunk duration H*T | **1.0 s** | **1.0 s** | 0.16 s |
| One step / tick as % of chunk | 2 % | 12.5 % | 12.5 % |

Each delay component as a fraction of the chunk:

| Component | pi0 robot | K-pi0 | K-stress | How K-pi0 gets there |
|---|---|---|---|---|
| Inference | 76-97 ms -> **8-10 %** | 90 ms -> **9 %** | 11 ms -> 7 % | server pads inference to 90 ms (`--min-infer-ms 90`) |
| Upload | 2-3 camera images, ~60 KB: 5 ms on good Wi-Fi (0.5 %), ~100 ms at 5 Mbit/s (10 %) | **60 KB** padded request: same | 6 KB JSON: < 1 ms | request padded to 60 KB (`pad_bytes`) |
| Base RTT (Linode, dorm) | 45 ms -> **4.5 %** | **4.5 %** | 28 % | same wall-clock network |
| Delay spike (Wi-Fi) | 100-300 ms -> **10-30 %** | **10-30 %** | 60-190 % | same |
| Outage / roaming | 0.5-2 s -> **50-200 %** | **50-200 %** | 300-1250 % | same |
| Reply | ~1 KB actions | 1 KB | 1 KB | as is |
| Request rate | serial RTC: every s = 25 steps (0.5 s); freshness-first: as often as the link allows | up to 8 Hz (one per tick) | up to 50 Hz | |
| Uplink load at one request per tick | | 60 KB x 8/s = **3.8 Mbit/s** | 6 KB x 50/s = 2.4 Mbit/s | |

Residual mismatch (state it in the report): the tick is 12.5 % of the chunk, so delays are
quantised to 1/8 of a chunk (pi0: 1/50), and the guidance prefix d takes only the values
0-3 in K-pi0. H cannot change without retraining. K-stress is the regime the RTC paper
itself uses for Kinetix (d of 1-4 ticks with H = 8): every network effect is about 6x
larger relative to the chunk than on a pi0 robot, which is why it separates methods
clearly. Report both: K-stress as the stress test, K-pi0 as "what this means for a pi0
robot". K-pi0 episodes are 6.25x longer in wall-clock time, so K-pi0 is run mainly in the
simulator, with live spot checks.

## 2. Track S: simulator (this session)

| Step | What | Done when |
|---|---|---|
| S1 | **Realism upgrades.** Bottleneck rate + drop-tail queue in the link model (missing today: live loss3 failure came from the uplink not keeping up); request size per config (6 KB / 60 KB); inference time per config (11 / 90 ms); control period T (20 / 125 ms); live packet traces as link input. | unit tests; the live loss3 failure reproduces with the old cancellation rule and disappears with the new one |
| S2 | **Alignment.** Replay each live session's own packet trace with the same seeds and methods: dorm, delay30 (already recorded), then every new Track L run. Compare per method: success rate, stall %, executed observation age, requests/s, reply latency distribution, cancellation counts. | success within the 95 % CI of live, stall within 3 points, latency p50/p90 within 10 ms, for both methods on at least dorm, delay30 and loss3 |
| S3 | **Ablations** (K-stress and K-pi0; 3 tasks; 60 episodes per cell; dozens of cells in parallel). | tables with paired McNemar vs seq_s1 |

Ablation ladder (each row adds one part; all at s_min = 1):

| Method | Pipelining | Prefix | Adoption | Streams | Window |
|---|---|---|---|---|---|
| SEQ_s1 (baseline) | no | client | - | one | 1 |
| OR | yes | client | newest | one shared | adaptive |
| FIS_aw | yes | client | newest | per request + cancel | adaptive |
| FIS_compat | yes | client | compatible | per request + cancel | adaptive |
| OR_sp | yes | server | compatible | one shared | adaptive |
| **FIS_sp** | yes | server | compatible | per request + cancel | adaptive |
| FIS_sp_W1/2/4/8 | yes | server | compatible | per request + cancel | fixed |
| FIS_sp_nobackup | as FIS_sp without early backup | | | | |

Questions each comparison answers: OR vs SEQ and FIS_aw vs FIS_sp (does pipelining help and
does the prefix matter); OR_sp vs FIS_sp (do independent, cancellable streams matter: needs
loss or a bottleneck); fixed W vs adaptive (does the window matter: needs a bottleneck, i.e.
K-pi0 uploads on weak links); early backup on/off.

Conditions: strong (dorm trace), one-way delay sweep 0/15/30/45/60 ms, random loss 1 % and
3 %, time-based outages (3 % of time, mean 100 ms), bottleneck 5 and 2 Mbit/s (K-pi0), the
recorded weak traces (stationary hallway, capped walking), and every live trace from Track L.

## 3. Track L: live (experiment session)

Our server: Linode `wrtc-terry`, `45.56.120.177` (Dallas, Dedicated 4 vCPU, same type as
the teammate's), code in `/root/Wireless-RTC`, policy server in tmux session `rtc`,
impairments with `/root/netem.sh` (UDP 4434 and TCP 8766 only, both directions via ifb0).
Laptop: worktree `Wireless-RTC-repro`. Setup and the reproduction of the teammate's runs
(shakedown, delay30, loss3 reproduced) are in `../repro-status.md`.

Before each block of runs:

1. Update both sides to the same commit:
   - server: `cd /root/Wireless-RTC && git fetch && git checkout <commit>`, then restart the
     server (`tmux kill-session -t rtc` and start it again as in `repro-status.md`);
   - laptop: `git -C ..\Wireless-RTC-repro checkout <commit>`.
2. Extend `/root/netem.sh` with the new conditions, same scope (UDP 4434 / TCP 8766, both
   directions):
   - `delayN`: `delay N ms` each way, for N in 15, 45, 60;
   - `loss1`: `loss 1%`;
   - `rateN`: `rate N mbit` plus a 200 ms queue limit, for N in 5 and 2 (needed for K-pi0).
   Always end with `/root/netem.sh clear`.
3. Put the commit, the netem condition and the location in `--notes`. Record the output
   folder each run prints.

Delete the Linode instance when the live work is finished (it is billed until deleted).

| Step | Run | Config | Size | Purpose | Needs |
|---|---|---|---|---|---|
| L0 | loss3 again | K-stress, netem loss 3 % | 25 pairs/task (~20 min) | regression of the fix (old runs: 56-57 % of FIS_sp requests cancelled as upload_stuck; FIS_sp now uses backpressure and no upload cancellation). The run also writes `server_requests.csv` (every request as the server saw it) and per-request upload sent/acked/cancel times in `requests.csv`, to align the simulator on loss | commit with the fix |
| L1 | delay sweep: one-way +15, +45, +60 ms (0 and +30 done) | K-stress | 25 pairs/task each (~20 min each) | where serial collapses (round trip + 1 > H) and pipelining does not; alignment data | now |
| L2 | dorm, no netem | K-stress | +25 pairs/task (to 50) | power on the strong-link gain | now |
| L3 | loss 1 % | K-stress | 25 pairs/task | realistic residual Wi-Fi loss level | commit with the fix |
| L4 | OR_sp vs FIS_sp at +30 ms and loss 1 % | K-stress | 25 pairs/task | live check of the stream ablation | `or` mode in live_rtc (Track S code) |
| L5 | K-pi0 spot checks: dorm, +30 ms | K-pi0 | 15 pairs/task | live check of the pi0 mapping | K-pi0 options in live_rtc |
| L6 | real weak location(s), stationary, one AP if possible | K-stress (+ K-pi0 if time) | 25-50 pairs/task | main weak-Wi-Fi result | method frozen after S2/S3 |

Rules for every live run:

- Interleaved paired episodes are built in (`run`); never compare runs from different
  commits as pairs.
- Before L6, pick a spot where the laptop stays on one BSSID (check `wifi.csv` after the
  run; report AP switches). Walking or roaming runs are reported separately as limits.
- Check in the summary that `overrun_pct` is near 0 for both methods and that inference_ms
  in `requests.csv` is near 11 ms (K-stress) or 90 ms (K-pi0).
- Push each run folder (`runs/final/live-rtc/...`, CSVs in Git LFS) with a one-line note in
  `docs/live_experiments_linode.md`.

## 4. Order and dependencies

```
now ──► S1 realism upgrades ──► S2 align on dorm/delay30 ──► S2 align on L-runs ──► S3 ablations (parallel)
 │                                    ▲                            ▲                    │
 └► L1 delay sweep, L2 dorm ──────────┴─── traces ─────────────────┘                    ▼
 fix pushed ─► L0 loss3, L3 loss1 ──── traces ──────────────────────► S2     method frozen ─► L6 weak site
 or/K-pi0 code ─► L4, L5 ─────────────────────────────────────────────────► report tables
```

The report needs: live dorm, live delay sweep, live loss, one live weak site (main results);
the simulated ablation ladder and K-pi0 tables (mechanism); the alignment table (why the
simulator can be trusted).
