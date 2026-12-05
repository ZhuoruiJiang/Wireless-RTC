# Final-stage proposal: buffer- and network-aware inference scheduling for remote RTC

Status: draft, 2026-12-04. Nothing below has been implemented yet. All numbers
come from the midterm traces in `runs/midterm/` (branch `mininet-wifi`, Git LFS)
analysed with `scripts/trace_spikes.py`.

## 1. Why we are changing direction

Instructor feedback on the midterm report (paraphrased):

- Think beyond latency prediction. The interesting question is how the robot
  should adapt its inference and control strategy when wireless conditions change.
- Examples given: generate longer action sequences under poor conditions; request
  the next chunk earlier based on network conditions and the remaining action
  buffer. Adaptive inference scheduling is "particularly feasible given your
  current implementation".
- Evaluation: replay the same real Wi-Fi traces across methods for a fair
  comparison, and report task success rather than prediction accuracy.

Our own midterm data agree: under weak Wi-Fi every predictor had 14-17 % fallback
ticks and 21-27 % deadline misses (Table 4). Predictor choice changes guidance,
not whether a chunk arrives in time.

Longer action chunks are out of scope: H = 8 is fixed at training time, and a
new H means regenerating data and retraining a policy for every task. We will
say so in the report and list it as future work.

## 2. What the measured traces show

Weak setting = Table 1 weak session `064156` (stationary hallway, 10 min,
5,232 requests). Strong = the two dorm sessions.

| | Strong | Weak |
|---|---|---|
| RTT p50 / p95 / p99 / max (ms) | 11.6 / 16.8 / 25 / 957 | 17.7 / 95.2 / 237 / 2630 |
| Requests > 80 ms | 0.05-0.20 % | 6.96 % |
| Share of > 80 ms spikes that are a single request | 67-100 % | 81 % |
| Longest run of consecutive > 80 ms requests | 3 | 5 |

Further observations on the weak session:

- Spikes are hard to predict per request: P(> 80 ms) is 3.4 % after a fast
  (<= 20 ms) request and 20.6 % after a spike.
- Telemetry identifies bad periods, not individual spikes. Spike rate is 1.8 % at
  RSSI -72 dBm and 13.7 % at -90 dBm; 3.7 % with no spike in the previous 5 s and
  8.8 % with three or more. Reported link rate has no predictive value.
- The laptop switched back and forth between two 5 GHz APs (channels 116 and 161)
  25 times in 10 minutes while stationary. Requests > 160 ms are roughly twice as
  likely within 3 s of a switch, but most weak-Wi-Fi degradation comes from low
  signal, not from switching.
- Requests are 5.6 KB of JSON (about 4 TCP segments); responses are 1.2 KB.

Report fix needed: section 4.1 says the weak setting was collected while walking,
but the manifests and `docs/network_characterization.md` say all midterm weak
data are stationary.

## 3. Problem statement

The current client sends a request s_min = 4 ticks after the previous one, with at
most one request in flight. Request timing ignores both the remaining action
buffer and the network state; the delay predictor only sets the guidance prefix
d_hat. One late response therefore empties the buffer (RTC assumes d <= H - s and
has no recovery once a request is in flight).

Question: when should the robot request the next chunk, given how many actions it
has left and what the network has recently looked like, so as to maximise task
success?

## 4. Method: an inference scheduler

Every tick the scheduler decides whether to send a request. Inputs: remaining
executable actions R (runway), age of the outstanding request, recent RTT
quantiles and spike rate (optionally RSSI).

| Scheduler | Rule |
|---|---|
| B0 (midterm baseline) | Fixed s_min = 4, one request in flight |
| B1 | Fixed s_min = 1 or 2 |
| A1: buffer-triggered | Send when R <= ceil(q-quantile of recent RTT / 20 ms) + margin. Raise q in bad periods (high recent spike rate or low RSSI) so the request goes out earlier |
| A2: A1 + rescue request | If the outstanding request is overdue and R is about to run out, send one more request carrying the current observation, on an independent connection. At most two in flight. If the older response arrives first, use it and drop the newer one (its prefix was built against the older chunk) |

All schedulers use the same guidance prefix (rolling p50, best in the midterm) so
that differences come from scheduling only.

Side analysis for the report: choosing d_hat is a newsvendor problem. If an
underestimate (jump at the switch) costs c_u and an overestimate (stale actions)
costs c_o, the optimal d_hat is the c_u / (c_u + c_o) quantile of the delay
distribution. This explains why p50 beat p95 under weak Wi-Fi without needing a
new predictor.

## 5. The open question: isolated per-request events or link outages?

The existing probe sent one request at a time with an 80 ms pause, so it cannot
tell whether two requests sent 20 ms apart see independent delays. The two cases
call for different mechanisms, but the scheduler covers both:

| | Case A: per-request events | Case B: link outages |
|---|---|---|
| What it means | A lost/retried packet delays one request; a request sent 20 ms later is unaffected | Everything sent during the outage is delayed until it ends |
| Mechanism that helps | A2 rescue request | A1 requesting earlier (enter the outage with a full buffer); fast recovery after the outage (keep sending the newest observation, server computes only the newest) |
| Does not help | - | Rescue requests and redundant requests: nothing gets through during the outage |
| Replay starvation, weak | B0 11.1 % -> 1.8 % with a rescue request after 2 ticks | B0 4.6 % -> 3.6 % with s_min = 1, 3.4 % with a request every tick (proxies; A1 itself not simulated yet) |
| Main story of the report | Deadline-aware scheduling plus independent transport | Buffer management and recovery; remaining starvation is unavoidable without a longer H |
| Extra requirement | Rescue requests must use an independent connection: with one TCP connection (or one SSH process multiplexing two forwards) a loss blocks the later request too, turning case A into case B | None |

Reality is probably a mix. Either way the scheduler is the method; the
measurement decides which component carries the result and how to set the replay.

Replay numbers above measure starvation only, not task success.

## 6. Measurements

- M0, no new code: at the weak location, run live blocks with s_min = 1 and
  s_min = 4, interleaved in the same session. Replay predicts opposite directions:
  case A, fallback rises (11.1 % -> 18.3 %, more requests means more exposure to
  spikes while only one is in flight); case B, fallback falls (4.6 % -> 3.6 %).
  Also serves as the B1 baseline.
- M1, small new code (optional, more precise): a probe that sends a request every
  20 ms, alternating between two independent SSH tunnels (two ssh processes),
  recording send time and RTT. Compare P(second slow | first slow) with
  P(second slow). The policy server must handle two connections at once
  (`socketserver.TCPServer` is serial today; a threaded server is fine for the
  probe operation).
- Optional: TCP retransmission counters on the server (`ss -ti`) during M1.

## 7. Evaluation (as the instructor suggested)

- Trace-driven replay with the real Kinetix simulator and the real policy. Each
  request's network delay is looked up in the recorded weak trace at its send
  time. Trace RTTs already include server inference.
- Every method sees the same trace segments and the same episode seeds. Several
  trace offsets per method to estimate variance.
- Sample size: a few hundred episodes per task per method (midterm had 20).
- Tasks: `catcher_v3`, `hard_lunar_lander`, `mjc_walker`.
- Metrics: task success (primary); fallback ticks, boundary action jump,
  requests per second (cost).
- Sensitivity: report both delay mappings (case A: each request takes the next
  trace sample; case B: a request sent during a slow sample arrives when that
  sample completes).
- Live validation at the weak location: best adaptive scheduler vs B0, plus M0.

## 8. Implementation plan

1. Replay harness: reuse the control loop in `client/live.py`; replace the RPC
   client with a trace-driven transport and a local `KinetixPolicy`; advance time
   in logical ticks without sleeping. Official checkpoints are public
   (`scripts/download_checkpoint.py`, Google Cloud Storage) and the policy has run
   on a laptop CPU before.
2. Baselines B0, B1 in the harness; check B0 replay against the midterm live
   fallback rates.
3. Schedulers A1, A2; run on weak and strong traces.
4. Live: M0 and the final comparison at the weak location.
5. Write-up.

### Replay harness (implemented)

`src/wireless_rtc/trace_replay.py`, configured by `configs/trace_replay.json`
(explicit trace selection, tasks, schedulers, delay mappings). Results are
SIMULATED and labelled as such in every manifest.

```powershell
uv run --no-sync python -m wireless_rtc.trace_replay --config configs/trace_replay.json --tasks catcher_v3 --mappings indexed --output-root runs/trace-replay --tag catcher_v3-indexed
uv run --no-sync python -m wireless_rtc.trace_replay --merge runs/trace-replay/<run1> runs/trace-replay/<run2> --output-root runs/trace-replay --tag merged
```

- Episode e of every scheduler starts at the same trace offset (stride 7.919 s)
  and uses the same seed (42 + e), so all methods face the same delays.
- Up to two requests may be in flight. A response is applied only if its prefix
  was built from the chunk executing on arrival; otherwise it is counted as
  `inconsistent` and discarded.
- Policy: official epoch-24 checkpoints (`scripts/download_checkpoint.py`),
  hashes identical to the midterm server. Runs on CPU at roughly 1-2 s per
  episode after JAX compilation.
- Unit tests: `tests/test_trace_replay.py`.

## 9. Possible extensions

- Uplink payload: binary encoding, server-side storage of the previous chunk
  (client reports only which chunk and step it is executing), and for image
  policies JPEG/video compression. Evaluate with the probe's `--payload-bytes` and,
  later, pi0.5 on LIBERO.
- Training-time RTC with delays sampled from the measured Wi-Fi distribution (the
  upstream Kinetix code has a `simulated_delay` option with fixed weights).
- Longer horizon H (requires retraining).

## 10. Ideas considered and dropped

| Idea | Why dropped |
|---|---|
| Multipath (two Wi-Fi links, Wi-Fi + cellular) | One Wi-Fi adapter connects to one AP; if cellular alone is better, use cellular |
| Many redundant candidate requests per switch | Large compute and uplink cost for pi0.5; little help during outages |
| Guidance weights from the delay survival function | Not principled (switch-time probability, not execution probability, sets the jump); kept only the newsvendor analysis |
| Comparing fallback actions (zero / hold / decay) | Not needed |
| Payload shrinking as the main contribution | Transport engineering with limited novelty; kept as an extension |
