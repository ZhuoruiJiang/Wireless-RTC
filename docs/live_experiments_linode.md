# Live task experiments on the Linode server (Dec 2026)

These runs are separate from the teammate's experiments on the `fis-adaptive` branch
(simulation and their own live runs). The policy loop ran on the laptop and model
inference ran on a remote server, in real time, over real Wi-Fi. Use different labels
when reporting the two sets of results; do not pool them.

## Common setup

| Item | Value |
|---|---|
| Server | Linode Dallas, Dedicated 4 CPU / 8 GB, JAX CPU, inference about 11–12 ms |
| Client | Laptop: environment, 20 ms control loop, chunk H = 8 |
| Network | Dorm Wi-Fi (utexas, 6 GHz); netem conditions add impairment on top of it |
| s_min | 1 |
| Pairing | Methods share seeds per trial; paired McNemar tests |

Network conditions (`/root/netem.sh` on the server, applied to the experiment ports only):

| Label | Meaning | Type |
|---|---|---|
| dorm / strong | No added impairment | Real Wi-Fi |
| delay30 | +30 ms each way | Real Wi-Fi + emulated impairment |
| loss3 | 3% random loss each way | Real Wi-Fi + emulated impairment |
| burst20 | Gilbert–Elliott `gemodel 0.1546% 5% 100% 0%` | Real Wi-Fi + emulated impairment; **invalid** (see below) |
| hallway replay | Recorded hallway trace replayed | **Emulated**, not a live hallway run |

burst20 counts packets, not time, so it unfairly punishes whichever method sends more.
Windows TCP aborts after 5 retransmissions and the FIS control channel times out. Do not
use it as a result.

## Experiment A: SEQ vs OR (branch `isr-freshness-first`, `runs/live-or/`)

- Code: `src/wireless_rtc/server/pipelined.py` (TCP 8766, one inference slot, immediate
  `busy` reply) and `src/wireless_rtc/client/live_or.py`.
- Transport: TCP, one connection. Adoption: newest reply.
- Tasks: grasp_easy, chain_lander, hard_lunar_lander, mjc_half_cheetah; 30 trials each,
  seed base 1000.

| Condition | SEQ | OR | Note |
|---|---|---|---|
| dorm | 99.2% | 91.7% | OR worse, p = 0.012; most OR-only failures come from switching chunks, not stalls |
| delay30 | 0.8% | 75.0% | discordant pairs 89/0 |
| loss3 | 73.3% | 86.7% | discordant pairs 25/9, p = 0.009 |
| burst20 | 108/120 | 104/120 | invalid condition |

## Experiment B: FIS_sp vs seq_s1 (branch `fis-adaptive`, `runs/final/live-rtc/`)

- Code: the teammate's `wireless_rtc.isr.live_rtc` at commit bcb4c07 (QUIC, UDP 4434),
  run by us on the same server. FIS_sp = server-held prefix + compatible adoption + early
  backup + adaptive window.
- Tasks: catcher_v3, hard_lunar_lander, mjc_walker; 25 pairs each (75 total).
- Upload-stuck rule: the old time-based rule (cancel an unacknowledged older upload after
  a PTO deadline). Under loss3 it cancelled 56.5% of FIS_sp requests. It has not been
  replaced yet; results under loss may change once it is.

| Condition | seq_s1 | FIS_sp | Note |
|---|---|---|---|
| dorm | 66.7% | 84.0% | discordant pairs 19/6, p = 0.015; stale prefix 0% |
| delay30 | 0% | 24.0% | p < 0.001 |
| loss3 | 44.0% | 22.7% | p = 0.002; FIS_sp stalls 51% (upload-stuck cancellations) |
| burst20 | — | — | session failed at initialize; invalid condition |
| hallway replay (emulated) | 12.0% | 6.7% | p = 0.34 |

Experiments A and B use different task sets, transports and code, so their numbers
cannot be compared directly.

## Experiment C: six-method ablation (branch `fis-adaptive`, `configs/live_rtc_ablation.json`)

Methods RTC, SEQ, OR, OR_sp, FIS, FIS_sp; tasks catcher_v3, hard_lunar_lander, mjc_walker;
30 episodes per task. Results table: `docs/ablation_results.md`.

- `runs/final/live-rtc/strong/development/check-*`: quick checks while fixing OR (adaptive
  window) and FIS (upload cancellation); development only.
- `runs/final/live-rtc/strong/test/ablation-dorm-*` (three folders): dorm, no netem, code
  before 4e6cdb6. Superseded; rerun with the merged code.

## Experiment D: runs on the second server `wrtc-terry` (45.56.120.177)

A second Linode of the same type (Dallas, `g6-dedicated-4`, Ubuntu 24.04.5, JAX CPU,
inference p50 12.5–13.5 ms), set up with `scripts/linode/server_setup.sh`. Impairments come
from `scripts/linode/netem.sh` (`clear | status | delayN | lossN`; UDP 4434 and TCP 8766
only, both directions via ifb0; verified: delay30 raised the UDP RTT on port 4434 from 22.8
to 85.8 ms while another port stayed at 23.4 ms; loss3 measured 2.9–3.1 % each way in every
session's packet trace). Client: a different laptop whose Wi-Fi card has no 6 GHz, so
"dorm" here is the same AP over **utexas 5 GHz** (BSSID `08:7b:87:a8:3b:8f`), not 6 GHz.
Reproduction runs used eduroam 5 GHz in the same room. Do not pool these runs with
Experiments B/C: different server, band and (for some runs) code.

All folders are `runs/final/live-rtc/strong/<split>/<tag>-<UTC>/`. Pairs = seeds per task x 3
tasks. Discordant = (only the method succeeded / only the baseline succeeded), exact McNemar.
Console output of each run: `runs/final/live-rtc/terry-console-logs/`.

| Folder | Commit | Condition | Pairs | Result |
|---|---|---|---|---|
| `development/terry-shakedown-20261206-022430-254371Z` | 6a06bb4 | eduroam, clear | 9 | seq_s1 6/9, fis_sp 9/9 |
| `test/terry-netem-delay30-20261206-022655-268073Z` | 6a06bb4 | eduroam, delay30 | 75 | seq_s1 0 %, fis_sp 37.3 %; 28/0, p = 7.5e-9 (reproduces B) |
| `test/terry-netem-loss3-20261206-023543-180136Z` | 6a06bb4 | eduroam, loss3 | 75 | seq_s1 60.0 %, fis_sp 21.3 %; 3/32; upload_stuck 56.9 % of fis_sp requests (B: 56.5 %) |
| `test/terry-dorm-clear-20261206-030118-507579Z` | 6a06bb4 | dorm, clear | 128 | status **error**: 129th serial episode (walker seed 70) failed to initialize (stream leak, fixed in 70796de). Completed pairs are valid |
| `test/terry-dorm-clear-walkerfill-20261206-035607-397597Z` | 4e6cdb6 | dorm, clear | 22 | walker seeds 70–91 (`configs/live_rtc_walker_fill.json`). With the run above: 150 pairs, seq_s1 72.7 %, fis_sp 90.0 %; 34/8, p = 6.9e-5 |
| `test/terry-dorm-delay15-20261206-031350-364111Z` | 6a06bb4 | dorm, delay15 | 75 | seq_s1 60.0 %, fis_sp 66.7 %; 18/13, p = 0.47 |
| `test/terry-dorm-delay30-new-20261206-033736-687474Z` | 4e6cdb6 | dorm, delay30 | 75 | seq_s1 0 %, fis_sp 34.7 %; 26/0, p = 3e-8 |
| `test/terry-dorm-delay45-new-20261206-034607-519687Z` | 4e6cdb6 | dorm, delay45 | 75 | seq_s1 2.7 %, fis_sp 8.0 %; 6/2, p = 0.29 (response time near the 160 ms chunk) |
| `test/terry-L0-loss3-20261206-032505-672845Z` | 4e6cdb6 | dorm, loss3 | 75 | L0: seq_s1 38.7 %, fis_sp 70.7 %; 29/5, p = 3.9e-5; upload_stuck 0 %, fis_sp stall 2.9 %, 1584 backpressure-held ticks |
| `test/terry-L0-clear-regression-20261206-033320-395305Z` | 4e6cdb6 | dorm, clear | 30 | seq_s1 83.3 %, fis_sp 93.3 %; 0 held ticks (backpressure never engages without loss) |
| `development/terry-L4-shakedown-20261206-041854-765473Z` | 22d9033 | dorm, clear | 3 | 5-method smoke test |
| `test/terry-L4-strong-20261206-042036-660957Z` | 22d9033 | dorm, clear | 90 | L4, `configs/live_rtc_ablation5.json` (SEQ, OR, OR_sp, FIS_compat, FIS_sp): 85.6 / 75.6 / 86.7 / 67.8 / 78.9 % |
| `test/terry-L4-loss3-20261206-044106-435896Z` | 22d9033 | dorm, loss3 | 90 | L4: 48.9 / 40.0 / 43.3 / 46.7 / 58.9 %; FIS_sp vs OR_sp 23/9, p = 0.02 |

L4 paired comparisons (strong; loss3): OR vs SEQ 7/16, 12/20; OR_sp vs OR 17/7, 14/11;
FIS_sp vs FIS_compat 21/11, 30/19; FIS_sp vs OR_sp 9/16, 23/9; FIS_sp vs SEQ 5/11, 23/14.
Stale prefix: OR 98.2 % / 93.8 % of adopted replies, 0 % for every server-prefix method.

Notes:

- 0 and +15 ms ran on 6a06bb4, +30 and +45 on 4e6cdb6. Without loss the two versions behave
  the same for fis_sp (0 upload_stuck cancellations under the old rule, 0 held ticks under
  the new one), so they form one sweep, but label the commit per point.
- **Open discrepancy:** on the strong link L4 shows no FIS_sp gain over SEQ (78.9 vs
  85.6 %), unlike the dorm-clear run (90.0 vs 72.7 %). In that run seq_s1 response time p50
  was 44–46 ms against 40 ms for fis_sp and 40 ms for serial in every other strong run, with
  no upward trend over the run (so not the stream leak). Cause unknown.
- `terry-dorm-delay45-new` and `terry-dorm-clear-walkerfill` ran while simulations were
  running on the same laptop: control-loop overrun 1.2–3.1 % (other runs 0.0–0.35 %).
- Seq results vary a lot between sessions under loss3 (38.7, 44.0, 60.0 %) with the same seq
  code and inference time; network response time differed (p50 34 vs 42–43 ms). Compare
  methods only within a run.
- **Aborted, not pushed and not to be used:** `terry-dorm-delay20-20261206-032123-331123Z`
  (stopped after 3 s, +20 ms dropped from the sweep), `terry-dorm-delay30-20261206-032126-125187Z`
  and `terry-dorm-delay45-20261206-032149-078325Z` (stopped when the sweep was paused for L0).
  Their console logs (`l1l2-delay20/30/45.log`) are kept with the others.
- `wrtc-terry` is deleted after these runs; rebuild with `scripts/linode/server_setup.sh`.
