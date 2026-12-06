# Freshness-first RTC with a server-held prefix (FIS_sp)

Status: 2026-12-05. Method implemented in the packet-trace simulator (`isr/sim_run.py`) and
in the live QUIC client/server (`isr/live_rtc.py`). Simulated results below; live Wi-Fi
results pending (field test, section 5).

## 1. Problem

Remote RTC: the robot executes a chunk of H = 8 actions at 20 ms per tick; a remote
server inpaints the next chunk from the newest observation, frozen on a guidance prefix
(the actions the robot will execute while the request is in flight).

The tuned serial baseline (`SEQ_s1`: one request in flight, next request the tick after
a reply) has two limits that come from waiting for one request at a time:

1. **Freshness is capped by the round trip, not by s_min.** Even with s_min = 1 the next
   request leaves only when the previous reply arrives, so the robot switches chunks once
   per round trip (about 3 ticks on good Wi-Fi). Executed observation ages are spread
   evenly over 3, 4 and 5 ticks.
2. **One slow request starves the robot.** During a short outage the single outstanding
   request (and its retransmissions) blocks everything; when the buffer of 8 actions runs
   out the robot stalls.

## 2. Method

Four parts; the first two are the transport, the last two make pipelining usable by RTC.

| Part | What it does | Code |
|---|---|---|
| Freshness-first streams (FIS) | One QUIC stream per request; superseded or expired requests are cancelled (RESET_STREAM / STOP_SENDING); the server has one inference slot, rejects with BUSY when busy and skips requests older than the newest it served. Stale data is never retransmitted or queued. | `isr/logic.py`, `isr/live_quic.py` (teammate) |
| Adaptive window | Send the newest observation every tick while fewer than W requests are outstanding. W starts at 2, +1 every 10 ticks without a give-up, halved on a give-up (no reply after H ticks), within [1, 8]. | `AdaptiveWindow` |
| **Server-held prefix** | The server guides each new chunk on the newest chunk *it* produced, shifted to the request's observation tick, instead of on the chunk the robot was executing when it sent the request. The reply says which chunk its prefix continues (`prefix_tick`). | `RtcServerProtocol._request`; `sim_run.run_episode(server_prefix=True)` |
| Backpressure, no upload cancellation | While an earlier upload still has data waiting in the QUIC send buffer (the congestion window cannot carry it), the client skips the tick and sends the newest observation once the buffer has drained. Uploads that have left are never cancelled for being slow; only superseded and expired requests are. | `run_episode(..., backpressure=True)`, `cancel_rule="none"` (`ClientBook.sent`) |
| Compatible adoption + early backup | The robot switches at once to a reply whose prefix continues the chunk it is executing. Other replies are kept as a backup (newest wins), used when the runway is at most the predicted delay + 1 ticks. | `run_episode` (both files), `adopt="compatible"`, `early_backup` |

### Why the server-held prefix is needed

Naive pipelining (`FIS_aw`: send every tick, adopt the newest reply, prefix built by the
client) has replies arrive every tick, but each was guided on the chunk that was executing
when it was *sent*. By the time it arrives the robot has already switched (98 % of switches
in the simulator). RTC freezes the first d actions to that older chunk, and with a switch
every tick the robot only ever executes those frozen actions: the reply is 3 ticks old but
the actions come from an older plan, and every switch is a small jump. On good Wi-Fi this
was *worse* than serial (catcher 30 vs 39, walker 25 vs 34 of 60).

Adopting only compatible replies removes the jumps but throws most replies away; freshness
falls back to serial (`FIS_compat`).

With replies arriving in order, the chunk the robot will be executing when reply k
arrives is reply k-1, which is exactly the newest chunk the server produced when it
computed reply k. So the server is the one party that knows the right prefix. With the
server-held prefix every reply is compatible (0 inconsistent replies on the good trace),
the robot switches every tick without jumps, and the executed observation age is constant
at the round-trip floor (96 % at 3 ticks, vs 3/4/5 evenly for serial). When a reply is
lost the next ones are incompatible; the robot keeps executing and falls back to the
newest backup before the buffer runs out.

### Why backpressure instead of cancelling slow uploads

The first live runs used the original rule 3.2: cancel an older upload not acknowledged
within one probe timeout. Under 3 % random loss (netem, live) it cancelled 56-57 % of
FIS_sp requests in two independent sessions (teammate's server and ours), and FIS_sp fell
below serial (21-23 % vs 44-60 %). An upload that has left the client is in the network;
cancelling it frees nothing, and under random loss most "slow" uploads only wait for one
retransmission. When loss shrinks QUIC's congestion window, requests sent every tick also
share it round-robin, so none finishes. Backpressure keeps the uplink to one fresh upload at
a time instead. Simulated 3 % loss (60 episodes): catcher 29 vs 12 for serial (p = 0.002)
with backpressure, 12 with the old rule; mjc_walker 15 vs 2 (p = 0.002), 6 with the old rule.
Limit: backpressure sees only what QUIC holds back. A bottleneck that queues without
dropping (bufferbloat) is invisible to it; the adaptive window (give-ups) covers that case.

### Why it helps under short outages

Several requests are in flight; after an outage the first one through restores the
buffer, and the server always computes on the newest observation it has. The serial
client must wait for its one request (and QUIC's backed-off retransmissions).

## 3. Simulated results

The simulator matches live runs without random loss and is too optimistic under loss
(`docs/sim_alignment.md`), so simulated results are reported only without loss. The
results to cite are in `docs/results_summary.md` (section 4): seven methods (RTC, SEQ, OR,
OR_sp, FIS, FIS_compat, FIS_sp), 180 paired episodes per method and condition, on the
strong Wi-Fi trace, the same trace with +15/+30/+45 ms each way, and a live dorm trace.
Config `configs/isr_ablation_kstress.json`; runs `runs/final/isr-sim/ablation-kstress/`;
tables `scripts/ablation_tables.py`.

Main simulated findings (paired McNemar):

- FIS_sp vs SEQ on the strong trace: 86.7 % vs 72.8 % (+13.9 points, p = 0.001).
- Serial collapses once the response time exceeds 4 ticks (80 ms): at +15 ms on this trace
  (about 81 ms) SEQ is at 0 % and FIS_sp at 58.3 %. FIS_sp holds to about 7 ticks (140 ms).
- Server-held prefix (FIS_sp vs FIS_compat): +27.8 points on the strong trace
  (p = 3e-9), +26.7 at +15 ms, +13.3 at +30 ms. Compatible adoption alone does not help
  (FIS_compat vs FIS about 0); naive pipelining is worse than serial on the strong trace
  (OR vs SEQ -12.8, p = 0.013).
- Without loss, independent streams and one shared stream give identical results (no
  head-of-line blocking); their benefit appears under loss in live runs.

Earlier exploratory simulations (before the alignment: 10 ms server time, no host
processing, the old upload rule for some rows) are superseded and their runs are not kept
in the repository. They motivated the design decisions below; do not cite their numbers.

- A minimum hold of 3 ticks per chunk (`FIS_sp_h3`) conflicts with the server-held prefix
  (the server assumes the newest reply is adopted) and hurt catcher; dropped.
- A bursty-loss model that counted burst length in datagrams (`BurstLossLink`, `burst`)
  favours methods that send more packets; bursts are now defined in time
  (`TimeBurstLossLink`, `burst_ms`).
- A desk test of the live code (loopback, emulated link) is a functional check only;
  emulated performance did not match live runs.

## 4. Tools

- `python -m wireless_rtc.isr.live_rtc serve`: QUIC policy server (real policies).
  `--emulate-trace PHASE_A_DIR [--emulate-loss P --emulate-burst-ms MS]` turns the link
  into a recorded packet trace for desk testing (results are emulated, not live Wi-Fi).
- `python -m wireless_rtc.isr.live_rtc run`: interleaved paired comparison (methods
  alternate per episode seed). Writes `episodes.csv`, `requests.csv`, `wifi.csv`,
  `manifest.json` (summary with paired McNemar), and `packet_trace/packets_{up,down}.csv`:
  every datagram of the session matched across both ends by content hash, i.e. a packet
  trace of the live traffic itself, in the format `isr/trace_link.py` loads, so the session
  can be replayed in the simulator afterwards without separate probes.
- `TraceLink(..., max_outage_ms=200)` (condition key `max_outage_ms`): derived trace with
  long outages cut down; the raw recording is not modified.

## 5. Field test

### Server (once)

On a machine reachable over UDP (the Dallas Linode works from eduroam):

```bash
cd /root/wrtc-isr && git fetch && git checkout fis-adaptive && git pull
git submodule update --init --recursive             # Kinetix levels
ls checkpoints/24/policies                           # worlds_l_{catcher_v3,hard_lunar_lander,mjc_walker}.pkl
PYTHONPATH=src /root/projects/Wireless-RTC/.venv/bin/python -c "import jax, aioquic; print(jax.devices())"
tmux new -d -s rtc 'cd /root/wrtc-isr && PYTHONPATH=src /root/projects/Wireless-RTC/.venv/bin/python -m wireless_rtc.isr.live_rtc serve --host 0.0.0.0 --port 4434 --checkpoint-dir checkpoints/24/policies 2>&1 | tee -a /root/rtc-server.log'
```

UDP port 4434 must be open. Inference time is reported per request (`inference_ms`); on a
CPU server check it stays well under one tick (20 ms), or results will be dominated by
compute rather than the network.

### Laptop

Branch `fis-adaptive`, `aioquic==1.9.2` in the virtual environment, checkpoints in
`checkpoints/24/policies` (same files as the server). Charger on, no VPN, lid open.

1. Dorm shakedown (about 5 minutes; checks connectivity, no stalls, rates):

```powershell
$env:PYTHONPATH="src"; ..\Wireless-RTC\.venv\Scripts\python.exe -m wireless_rtc.isr.live_rtc run --server 45.56.67.233 --port 4434 --episodes-per-task 3 --setting strong --split development --tag shakedown --notes "dorm desk, stationary"
```

2. Dorm, strong Wi-Fi, for results (about 35 minutes): as above with `--episodes-per-task 50
   --split test --tag dorm-strong`. 50 pairs per task are needed for a per-task test; the
   simulated effect on good Wi-Fi is large only for mjc_walker.

3. Each weak location (about 20 minutes: 25 episodes per task, both methods, packet trace
   recorded from the session's own traffic):

```powershell
$env:PYTHONPATH="src"; ..\Wireless-RTC\.venv\Scripts\python.exe -m wireless_rtc.isr.live_rtc run --server 45.56.67.233 --port 4434 --setting weak --split test --tag hallway-weak --notes "WHERE, stationary or walking, signal"
```

Use `--setting walking` when moving. Output: `runs/final/live-rtc/<setting>/<split>/<tag>-<UTC>/`.
At the end the summary prints success, stall %, requests/s, control-loop overrun % per
method and the paired McNemar test. A session where `overrun_pct` differs a lot between
methods is suspect (the laptop could not keep the 20 ms loop).

Best location: weak but mostly connected (delay spikes and short outages, as in the
stationary hallway midterm session). Where every method stalls most of the time (long
outages) no method can help and the comparison says little.
