# Task success under different Wi-Fi conditions (SIMULATED)

Trace-driven simulation (docs/isr_simulation.md): real Kinetix physics and policy,
real aioquic transport in logical time, every datagram dropped or delayed as a
recorded packet trace says. **Not live Wi-Fi rollouts.**

## Setup

| | |
|---|---|
| Wi-Fi conditions | **strong**: dorm desk, stationary (packet trace `strong-desk-20261205-070657-410793Z`, phase A, 900 s; no loss). **walking**: hallway, walking the whole time (`hallway-20261205-153003-504847Z`, phase A, 900 s; ~16 % loss each way, 37 AP switches, 11 802.1X re-authentications, 4 disconnections, outages up to ~78 s) |
| Path | Laptop to a Dallas server: ~25 ms base RTT; 10 ms inference |
| Tasks | All 12 Kinetix levels, official epoch-24 checkpoints |
| Methods | **SEQ** (one request in flight), **OR** (overlap, one shared QUIC stream), **IS** (independent streams, stale data still retransmitted), **FIS** (freshness-first independent streams: superseded/expired requests and replies cancelled, server skips stale observations). All s_min = 4, H = 8, 20 ms ticks. On walking also *_d4: fixed guidance prefix d = 4 instead of the predicted delay |
| Trials | One every 5 s of trace (178 per condition and task); each trial: same trace window and seed for every method; 5 s network warm-up before each episode |
| Episodes | strong 4 methods, walking 8 variants: (4 + 8) x 12 x 178 = 25,632 |
| Compute | CPU (JAX on CPU) on cybertron5 |

## Results (12 tasks pooled, 2,136 episodes per row)

| Condition | Method | Success | Stall % | Exec. age (ticks) | Reply age p50 / p95 / p99 (ms) | Server busy % | Wasted inferences % |
|---|---|---|---|---|---|---|---|
| strong | SEQ, OR, IS, FIS | 1609 (75.3 % ± 1.8) | 0.0 | 4.37 | 60 / 60 / 60 | 0.0 | 2.0 |
| walking | SEQ | 302 (14.1 % ± 1.5) | 63.0 | 5.04 | 100 / 140 / 140 | 0.9 | 13.4 |
| walking | OR | 318 (14.9 % ± 1.5) | 60.4 | 5.01 | 80 / 140 / 140 | 14.4 | 24.8 |
| walking | IS | 321 (15.0 % ± 1.5) | 60.3 | 5.01 | 80 / 140 / 140 | 14.6 | 24.9 |
| walking | FIS | 321 (15.0 % ± 1.5) | 60.0 | 5.02 | 80 / 140 / 140 | 10.7 | 25.6 |
| walking | SEQ_d4 | 288 (13.5 % ± 1.4) | 62.7 | 5.04 | 100 / 140 / 140 | 0.9 | 13.3 |
| walking | OR_d4 | 304 (14.2 % ± 1.5) | 60.4 | 5.01 | 80 / 140 / 140 | 14.5 | 24.8 |
| walking | IS_d4 | 307 (14.4 % ± 1.5) | 60.3 | 5.02 | 80 / 140 / 140 | 14.6 | 24.9 |
| walking | FIS_d4 | 307 (14.4 % ± 1.5) | 60.0 | 5.02 | 80 / 140 / 140 | 10.8 | 25.6 |

± is the 95 % normal-approximation interval. Reply age: adoption tick minus observation
time of adopted replies (20 ms tick grid). Exec. age: observation age of each executed action.

**Paired success** (same task, window and seed; exact McNemar test):

| Condition | Comparison | First succeeds only / second succeeds only | p |
|---|---|---|---|
| strong | any pair | 0 / 0 | 1.0 |
| walking | OR vs SEQ | 78 / 62 | 0.21 |
| walking | IS vs OR | 5 / 2 | 0.45 |
| walking | FIS vs OR | 6 / 3 | 0.51 |
| walking | FIS vs SEQ | 83 / 64 | 0.14 |
| walking | FIS vs IS | 1 / 1 | 1.0 |

**Successes per task, walking** (SEQ / OR / IS / FIS, of 178; strong identical for all methods):

| Task | walking | strong |
|---|---|---|
| car_launch | 18 / 19 / 21 / 21 | 142 |
| cartpole_thrust | 19 / 22 / 22 / 22 | 126 |
| catapult | 20 / 24 / 24 / 24 | 96 |
| catcher_v3 | 18 / 18 / 18 / 18 | 117 |
| chain_lander | 37 / 41 / 42 / 42 | 178 |
| grasp_easy | 81 / 83 / 84 / 84 | 171 |
| h17_unicycle | 16 / 13 / 13 / 13 | 130 |
| hard_lunar_lander | 32 / 33 / 33 / 33 | 165 |
| mjc_half_cheetah | 31 / 31 / 31 / 31 | 171 |
| mjc_swimmer | 7 / 9 / 9 / 9 | 83 |
| mjc_walker | 8 / 7 / 6 / 6 | 91 |
| trampoline | 15 / 18 / 18 / 18 | 139 |

## Findings

1. **Strong Wi-Fi: all methods identical.** Replies arrive in ~45 ms, within the 80 ms
   request interval, so overlapping or independent streams change nothing.
2. **Walking hallway: no method changes task success significantly.** OR reduces stall
   by ~2.6 points and median reply age by 20 ms relative to SEQ (p = 0.21 on success);
   IS and FIS are indistinguishable from OR on success. FIS cuts server rejections by
   about a quarter (14.4 % to 10.7 %).
3. **The cause of failure is link outages longer than the action buffer.** A round trip
   cannot complete within 160 ms (one chunk) for 41 % of the walking trace; 230 dead
   stretches of at least 160 ms cover 37 % of the time (median 260 ms, p90 1.6 s, max
   78 s), and 55 % of 1.4 s windows contain one. In the trace these are mostly roaming,
   802.1X re-authentication and disconnections, not weak-signal loss. No request
   scheduling or stream policy can deliver actions during them.
4. **The fixed-d ablation matches the predicted-d results**, so the differences do not
   come from delay prediction.

The conditions under which OR and FIS should matter (reply time above the request
interval; scattered or bursty loss on a link that stays up) are tested in a separate
sweep on the strong trace with added delay and loss.

## Files

One run per task and condition part (`<task>-strong`, `<task>-walking`, `<task>-walking-d4`):
`manifest.json`, `episodes.csv` (one row per episode), `replies.csv` (one row per request:
timestamps, outcome, reply age and its parts), `summary.csv`. `combined-*/summary.csv`
summarises all runs (per condition, method and task).
