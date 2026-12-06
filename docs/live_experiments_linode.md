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
