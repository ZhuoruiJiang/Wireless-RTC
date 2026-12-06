# Simulator alignment with the live runs

Status: 2026-12-06. Question: can the packet-trace simulator (`isr/sim_run.py`) stand in
for live runs, so that ablations can be run at scale? Answer: **yes without random loss,
no (too optimistic) under random loss.** Live results are the main evidence; simulated
ablations are used only for conditions without loss.

## Method

Each live session (`isr.live_rtc run`) records a packet trace of its own datagrams
(`packet_trace/`, matched across both ends). The simulator replays every live episode on
that trace (`live_run` condition key):

- same seed, same trace time where the episode actually ran (`live_episode_starts`),
  separately for each method (live methods run back to back);
- the trace is sparse (datagrams 20-60 ms apart), so a simulated packet takes the fate of
  the recorded datagram nearest in time (`TraceLink(sparse=True)`); waiting for the next
  recorded datagram had added the gap as delay (loss3 trace: one-way p90 251 ms instead
  of 15 ms);
- the method rules of the code version the live run used (old upload-stuck rule for runs
  before 4e6cdb6, backpressure after).

Config `configs/isr_align_live.json`; runs `runs/final/isr-sim/alignment-live/`;
comparison `scripts/sim_alignment.py`.

## Result (live / simulated)

Network round trip = reply latency minus the server's own time (clock offsets cancel).

| Live session | Method | Success | Stall % | Mean executed age (ticks) | Round trip p50 (ms) | p90 (ms) |
|---|---|---|---|---|---|---|
| Dorm, teammate (75 pairs) | serial | 50 / 62 | 0.0 / 0.0 | 3.91 / 2.63 | 44 / 38 | 46 / 40 |
| | FIS_sp | 63 / 64 | 0.0 / 0.0 | 2.98 / 2.68 | 45 / 40 | 47 / 42 |
| Dorm, ours (128 pairs) | serial | 96 / 98 | 0.5 / 0.5 | 3.89 / 3.46 | 46 / 40 | 48 / 42 |
| | FIS_sp | 116 / 114 | 0.3 / 0.4 | 2.48 / 2.06 | 40 / 35 | 43 / 38 |
| +15 ms (75 pairs) | serial | 45 / 43 | 0.4 / 0.0 | 5.34 / 5.31 | 70 / 65 | 72 / 67 |
| | FIS_sp | 50 / 48 | 0.1 / 0.3 | 4.00 / 4.01 | 69 / 65 | 71 / 66 |
| +30 ms, ours (75 pairs) | serial | 0 / 0 | 63.4 / 57.3 | 6.03 / 5.92 | 106 / 101 | 108 / 102 |
| | FIS_sp | 28 / 37 | 4.9 / 2.5 | 5.32 / 5.04 | 100 / 95 | 102 / 98 |
| 3 % loss, L0 (75 pairs) | serial | 29 / 43 | 10.0 / 7.7 | 4.63 / 3.12 | 57 / 37 | 85 / 45 |
| | FIS_sp (backpressure) | 53 / 60 | 2.9 / 1.0 | 3.80 / 2.38 | 50 / 35 | 82 / 42 |
| 3 % loss, old rule (75 pairs) | FIS_sp (upload-stuck rule) | 16 / 67 | 45.5 / 0.9 | | | |

Findings:

1. **Without loss the simulator matches**: stall within 0-3 points, success mostly within
   the run-to-run spread, round trip about 3-5 ms too short. The constant part is host
   processing: the server's own time is 13-14.5 ms live vs 12 ms simulated, and the network
   round trip is about 3 ms longer live (Python, QUIC, JSON at both ends). Simulated
   ablations add 1.5 ms each way and use 14 ms of server time.
2. **Under 3 % random loss the simulator is too optimistic**: round trip p50 23-25 vs
   34-35 ms and p90 29-36 vs 61-68 ms; the old upload-stuck rule cancelled 56.9 % of FIS_sp
   requests live and 0.4 % simulated. Live, an FIS_sp request waits 10.8 ms (p50) / 29.8 ms
   (p90) in the client's own send queue under loss, 0.8 / 1.3 ms without; the simulator
   has almost none. Serial is also about 10 ms slower at the median under loss live.
3. **Ruled out** as the cause: the netem script (plain `loss random 3%`), Windows timer
   resolution (`run_precise` uses perf_counter and 1 ms timers), the server's inference
   holding the GIL (`server_block_frac` 0-1: no change), and control-loop work on the client
   (`client_busy_ms` 3-10 ms: no change). Finding it would need qlog from both ends.

## Consequences for the report

| Content | Evidence |
|---|---|
| No loss: strong Wi-Fi, delay sweep | live runs; simulated ablations (`configs/isr_ablation_kstress.json`) for more conditions and pairs |
| Random loss | live only (L0, L4); simulated numbers at most as a direction |
| Credibility of the simulator | this table |
