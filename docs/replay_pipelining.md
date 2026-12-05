# Request-level replay: how much does "not waiting" buy? (reference)

Status: 2026-12-05. Reference branch `replay-pipelining-reference`. SIMULATED
(logical time, local Kinetix policy, response times looked up in recorded traces);
not live Wi-Fi and not a transport simulation. The packet-level QUIC simulator on
branch `isr-freshness-first` is the main evaluation pipeline; this replay is a
quick cross-check of the scheduling question only.

## Question

On the walking payload-sweep session, how much task success is lost because a
serial client must wait for each reply before sending the next request, and how
much of it comes back if requests are sent without waiting (up to W in flight)?

## Setup

- Code: `src/wireless_rtc/trace_replay.py` (control loop mirrors `client/live.py`).
- Config: `configs/trace_replay_hallway_pipelining.json`. Tasks `catcher_v3`,
  `hard_lunar_lander`, `mjc_walker`; H = 8, 20 ms ticks; 100 episodes per task and
  condition; episode e uses seed 42 + e and the same trace offset for every scheduler;
  guidance prefix from a rolling p50 of recent response times.
- Link: walking session `runs/final/payload-sweep/walking/test/weak-hallway-20261205-034730-783530Z`
  (recorded as "weak-hallway", relabelled walking):
  - `hallway_serial20`: the 20 ms blocks of the cadence phase (a serial client that
    sends again as soon as the reply returns; no extra load), 88 s of trace, so the
    100 episodes reuse about 11 distinct trace segments.
  - `hallway_stream`: the 6-minute stream phase (a request every 20 ms over two TCP
    connections), which includes the queueing caused by that load: pessimistic.
  - Time-indexed mapping: a request sent at time t completes when the recorded
    request outstanding at t completed (at least the trace's 10th-percentile delay).
- Schedulers: B0 serial s_min = 4 (midterm); B1 serial s_min = 1 (tuned);
  A2 = B1 + one rescue request after 2 ticks; P_windowW = send the newest
  observation every tick while fewer than W requests are outstanding, apply any reply
  newer than the executing chunk. No rate control, inference time ignored (Kinetix
  ~4 ms, already inside the recorded delays). Replies whose RTC prefix was built on an
  older chunk are applied anyway and counted as `stale_prefix`, so their cost is
  included in the success rates.

## Results (3 tasks, equal weight; 300 episodes per row)

`runs/trace-replay/merged-pipelining-hallway-20261205-210921-132469Z/summary.csv`

| Scheduler | Success, serial20 link | Success, stream link | Fallback ticks (serial20) | Obs. age at execution (ticks) | Episodes with any fallback | Longest fallback p95 (ticks) | Stale prefix |
|---|---|---|---|---|---|---|---|
| B0 s_min = 4 | 41.0 % | 36.7 % | 18.5 % | 3.54 | 79 % | 45 | 0 % |
| B1 s_min = 1 | 48.0 % | 42.0 % | 18.7 % | 2.80 | 71 % | 48 | 0 % |
| A2 s_min = 1 + rescue | 52.3 % | 43.0 % | 17.8 % | 2.81 | 72 % | 47 | 0 % |
| P_window2 | 53.3 % | 46.0 % | 16.9 % | 2.68 | 67 % | 43 | 24 % |
| P_window4 | 56.3 % | 50.0 % | 15.2 % | 2.45 | 63 % | 49 | 48 % |
| P_window8 | **62.7 %** | **51.7 %** | 13.5 % | 2.35 | 60 % | 44 | 53 % |

Per task (serial20 link), B1 / P_window8: catcher 54 / 69, lunar lander 67 / 80,
walker 23 / 39.

## Reading

- Sending without waiting raises success by about 15 points over the tuned serial
  client on the unloaded link and about 10 points on the loaded (stream) link. Most of
  the gain needs many requests in flight (W = 8 is close to one request per tick);
  W = 2 gives about 5 points.
- The worst case does not improve: the longest fallback (~0.9 s at p95) comes from
  outages longer than a chunk, which no scheduling on one link can bridge.
- About half of the applied replies under W = 4-8 had a prefix built on an older
  chunk; a consistent prefix (server-side plan) may add more.
- Why this differs from the FIS results on `isr-freshness-first`: that study uses a
  different, much harsher walking trace (link down ~37 % of the time, outages up to
  78 s, baseline success 14 %) and s_min = 4 for every method. Here the main lever is
  the request rate (one per tick), on a session whose failures are mostly delays
  shorter than a chunk.

## Suggested cross-checks in the QUIC simulator

1. SEQ, OR, FIS with s_min = 1 (and 2) on the walking packet trace.
2. The same methods on this payload-sweep walking session, to see whether the
   packet-level link model reproduces a gain of this size.

## Reproduce

```powershell
.venv\Scripts\python.exe -m wireless_rtc.trace_replay --config configs/trace_replay_hallway_pipelining.json --tasks catcher_v3 --traces hallway_serial20 --output-root runs/trace-replay --tag pipe-catcher_v3-hallway_serial20
# ... one process per task x trace (6 in total), then:
.venv\Scripts\python.exe -m wireless_rtc.trace_replay --merge runs/trace-replay/pipe-* --output-root runs/trace-replay --tag merged-pipelining-hallway
```

Needs `checkpoints/24/policies/worlds_l_{catcher_v3,hard_lunar_lander,mjc_walker}.pkl`
(`scripts/download_checkpoint.py --level <task>`). CPU only; one process takes about
30-60 minutes. The runs in this branch were made before the session was moved from
`weak/` to `walking/`; their manifests still show the old path.
