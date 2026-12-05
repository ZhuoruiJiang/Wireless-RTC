# FIS: Freshness-first Independent Streams

Status: design, 2026-12-05. Replaces the earlier ISR (Independent-Stream Requests)
prototype, which kept every stream reliable until delivery (called IS below).
Names: SEQ (formerly B0), OR, IS (formerly ISR-A), FIS (formerly ISR).

## 1. Goal

Setting: 50 Hz control, chunks of H = 8 steps (160 ms), a new request every
s_min = 2 ticks (40 ms) carrying the newest observation, one inference server that
runs one inference at a time and rejects requests while busy (no queue).

With Overlap Requests (OR) every request and reply shares one reliable, ordered
stream. A lost packet of an older request or reply blocks every newer message
behind it until the retransmission succeeds, so a request that already carries a
fresher observation waits for one whose observation is about to expire. Result:
older observations at execution and, when nothing arrives in time, an empty action
buffer (stall).

FIS keeps every request independent at the transport layer **and treats stale data
as worthless**: once a request or reply is superseded by a fresher one it is
cancelled, not retransmitted. A request that has to wait for a retransmission is
already stale; the bandwidth and the inference slot are better spent on the newer one.

FIS cannot help during a link outage, when nothing gets through on any stream. Its
benefit comes from losses while the link still delivers (see section 7).

## 2. Transport

- One QUIC connection. Each request opens its own client-initiated bidirectional
  stream; the reply returns on the same stream.
- Streams rather than QUIC DATAGRAM: a request is 5.6 KB today (images later), far
  above one datagram (~1.2 KB). Fragmenting would lose the whole request on any lost
  fragment. Streams keep normal loss recovery until the moment of cancellation.
- Cancellation uses QUIC's own frames (aioquic 1.9.2):
  - `QuicConnection.reset_stream(stream_id, error_code)` (RESET_STREAM): the sender
    abandons unsent and lost data. aioquic stops requeuing lost data of a reset
    stream (`QuicStreamSender.on_data_delivery` returns early once reset).
  - `QuicConnection.stop_stream(stream_id, error_code)` (STOP_SENDING): the receiver
    asks the peer to stop sending; the peer sees `StopSendingReceived` and resets.
  - Error codes: `SUPERSEDED = 0x1` (a fresher request/reply won), `EXPIRED = 0x2`
    (observation tick + H already passed), `STALE_AT_SERVER = 0x3`.
- Message framing on a stream: 4-byte length, then a compact binary header
  (request_id, observation_tick, predicted_steps, kind) and the payload. The request
  ends with FIN; the reply ends with FIN.

## 3. Client rules

A request is *live* until it is answered, cancelled or expired.

1. **Adopting a reply supersedes older requests.** When the reply of request k is
   adopted, every live request j < k is cancelled in both directions
   (`reset_stream` for any unfinished upload, `stop_stream` for its reply).
2. **Stuck uploads are abandoned when a new request is sent.** When request k is
   sent, any live request j < k whose upload is not fully acknowledged after the
   upload deadline is reset. The deadline is the transport's probe timeout without
   backoff, smoothed RTT + max(4 x RTT variance, 1 ms) + the peer's max ACK delay,
   with a floor of 40 ms: past that point QUIC itself would retransmit, so the upload
   is waiting for recovery and request k will usually reach the server first.
   A fixed 40 ms is too tight on a real path: on the Dallas server (RTT ~30 ms) the
   ACK of a request's last packet normally arrives with the reply, RTT + inference
   (~40 ms) after sending, and a fixed deadline cancelled healthy requests.
3. **Expired requests are cancelled.** When observation_tick + H <= current tick,
   the reply can no longer be executed; cancel it with `EXPIRED`.
4. **Out-of-order replies.** A reply whose request is older than the adopted chunk's
   request is never adopted; it may only serve as a backup tail (rule 5) and is
   otherwise discarded.
5. **Action adoption (unchanged from the current client).** Chunks are aligned by
   observation tick, expired actions are skipped, a reply compatible with the current
   plan is preferred at a normal switch, and when the current chunk runs out a still
   valid backup tail may fill the gap.

## 4. Server rules

Single inference slot, reject while busy, no queue (unchanged).

1. **Skip stale requests.** If an arriving request's observation_tick is not newer
   than the newest tick already inferred, reset its stream with `STALE_AT_SERVER`
   and do not run inference. Under FIS a newer request can overtake an older one.
2. **A new reply supersedes older replies.** When the reply for tick t is sent,
   reset every reply stream for an older tick that is still being transmitted.
3. **Busy rejections** are sent as a short reply with status `busy` and are excluded
   from delay prediction (section 5). Inference takes ~6-10 ms against a 40 ms
   request period, so rejections should be rare.

## 5. Delay prediction (guidance prefix d_hat)

RTC sets the guidance prefix from a predicted delay d_hat (rolling p50 of recent
reply delays). The methods change which delays the client observes:

- OR: replies queued behind a loss arrive late together; delays are inflated by
  head-of-line blocking, so d_hat is biased high (longer prefix, more stale actions).
- FIS: slow requests are often cancelled and their delay is never observed; using
  only completed replies would bias d_hat low, and during an outage (everything
  cancelled or outstanding) d_hat would not react at all.

What d_hat must predict is the delay of the reply that will actually be executed.
Under FIS a slow request is usually superseded, so the adopted replies are the
faster part of the distribution; predicting from them is the right target, as long
as outages are still seen. Rules, identical for every method:

1. **Censored rolling quantile.** The window holds one entry per request: the
   measured delay for answered requests, and for cancelled or still-outstanding
   requests the elapsed time so far as a lower bound ("at least"). The p50 is taken
   over these values. A lower bound above the median is counted correctly, so the
   estimate is exact whenever censored requests are slower than the median, and it
   rises promptly during an outage.
2. **Exclude busy rejections** from the window.
3. **Log prediction error.** For every adopted reply record d_hat (ticks), the actual
   delay in ticks, and the method; report error distributions per method.
4. **Fixed-d ablation.** Repeat the comparison with the same fixed d_hat (2 ticks)
   for every method. Only then do differences come from scheduling and transport
   alone; with the rolling predictor each method feeds the predictor different input.

## 6. Methods compared

Same policy, fixed s_min = 2, single inference server for all.

| Method | In flight | Transport | Stale data |
|---|---|---|---|
| SEQ: fixed s_min single request | 1 | one stream | n/a |
| OR | several | one shared stream | retransmitted |
| IS (ablation) | several | stream per request | retransmitted |
| **FIS** | several | stream per request | **cancelled** (rules 3.1-3.3, 4.1-4.2) |

IS isolates the value of abandoning stale data from the value of independence.

OR is evaluated on a single QUIC stream, not TCP, so that OR and FIS share the same
transport stack and network and differ only in stream use. A single QUIC stream has
TCP's semantics (reliable, in-order delivery; a lost packet blocks everything behind
it). Recorded TCP (payload-sweep stream phase) shows that blocking: on one connection a
later request never overtook an earlier one, and 74 % of followers of a slow request
were released within 5 ms after it.

## 7. Evaluation

Simulation in logical time on cybertron5 with the real aioquic stack and the real
Kinetix policy; no live hallway runs.

- **Link model, trace-driven.** Recorded Wi-Fi traces on branch
  `final-network-experiments` (`runs/final/payload-sweep/`: strong-desk, weak,
  hallway while walking). Periods when both recorded connections were stalled are link
  outages: packets sent during them are held and released when the outage ends
  (Wi-Fi mostly delays rather than drops). Single-connection stalls become
  per-packet extra delay or loss at the recorded rate. Base RTT from the Dallas
  Linode measurement (~25-28 ms) so that the setting reflects a real deployment path.
- **Link model, controlled loss.** The earlier slot-loss condition, for comparison
  with prior results.
- Same trace segments and episode seeds for every method; several trace offsets.
- Tasks: catcher_v3, hard_lunar_lander, mjc_walker.

Recorded network facts that frame the expected result (hallway, walking): link outages
dominate stall time (both connections stalled 33 % of the stream phase, 80 stalls
long enough to empty the buffer); single-connection stalls are frequent (~75/min)
but short (80-150 ms); a request sent 60 ms later on an independent connection
overtook a slow one in 25.6 % of cases, never on the same connection.

## 8. Metrics

- Primary: task success rate.
- Control: stall-step fraction; observation age at execution (distribution, p95, p99).
- Delay prediction: d_hat error per method (section 5.3).
- Cost: requests per second, server rejections, wasted inferences (replies cancelled
  or never adopted), streams cancelled by reason, retransmitted bytes.
- Application-level reply delay per method, with cancelled requests reported as
  censored ("at least") values, kept separate from the method-independent network
  delay of the trace.

## 9. Implementation plan

New package `src/wireless_rtc/isr/`, tests under `tests/`:

1. Message framing.
2. Logical-time QUIC link (two aioquic endpoints, event heap), driven by a recorded
   trace or by controlled loss.
3. Server (single slot, busy reject, stale skip, reply supersession).
4. Client scheduler and cancellation rules; censored delay predictor.
5. Episode runner with `KinetixPolicy`, reusing the control loop of `trace_replay.py`.
6. Unit tests: under controlled loss, FIS cancels the superseded streams, newer
   requests are not blocked, and no reset stream is retransmitted.

Implementation note: whether an upload is fully acknowledged (rule 3.2) is read from
aioquic's stream sender state, which is not public API; pin aioquic 1.9.2.
