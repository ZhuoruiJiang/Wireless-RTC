"""Trace-driven RTC experiments: SEQ, OR, IS and FIS over recorded Wi-Fi.

SIMULATED. The Kinetix physics and the policy run locally; requests and replies
travel as real QUIC (aioquic) between a client and a server endpoint in logical
time, and every datagram is dropped or delayed as the recorded packet trace says
(isr.trace_link). Results are labelled as simulated and must never be reported as
live Wi-Fi rollouts. See docs/isr_design.md for the methods.

Control loop (same conventions as trace_replay / client.live): 20 ms ticks, chunks
of H actions keep their observation-tick origin; a reply that arrives in
(t_{k-1}, t_k] is usable at tick k from index k - origin; it is applied only if its
guidance prefix was built on the chunk executing then ("inconsistent" otherwise)
and if it has not expired; an exhausted buffer executes the zero action while
physics advances (a stall tick).

Run:  python -m wireless_rtc.isr.sim_run --config configs/isr_sim.json --tag pilot
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

from wireless_rtc.client.schedule import delay_steps
from wireless_rtc.isr.sim_endpoints import SimEndpoints
from wireless_rtc.isr.trace_link import TraceLink
from wireless_rtc.run_paths import add_output_arguments, resolve_output
from wireless_rtc.tasks import TASKS, task_checkpoint

LABEL = "SIMULATED trace-driven QUIC replay (logical time, local policy); not a live Wi-Fi rollout"
REQUEST_BYTES, REPLY_BYTES = 5664, 1230
METHOD_MODES = ("seq", "or", "is", "fis")


class Predictor:
    """Delay prediction for the guidance prefix (docs/isr_design.md 5.1): rolling
    quantile over the last `window` non-busy requests, answered ones with their
    measured delay, unanswered ones with their elapsed time as a lower bound.
    `fixed_steps` replaces it with a constant (ablation 5.4)."""

    def __init__(self, window=8, q=0.5, initial_ms=60.0, fixed_steps=None):
        self.window, self.q, self.initial, self.fixed = window, q, initial_ms, fixed_steps
        self.order = []

    def sent(self, request_id):
        self.order.append(request_id)

    def steps(self, book, now_ms, control_ms):
        if self.fixed is not None:
            return self.fixed
        values = []
        for rid in reversed(self.order):
            r = book.requests[rid]
            if r.state == "busy":
                continue
            # Requests the method itself withdrew (superseded by a newer reply, or skipped by
            # the server as stale) say nothing about the network: without this, FIS's own
            # cancellations would count as ever-growing lower bounds and inflate d.
            if r.reply_ms is None and r.state in ("cancelled", "server_cancelled") \
                    and r.reason in ("superseded", "stale_at_server"):
                continue
            values.append((r.reply_ms if r.reply_ms is not None else now_ms) - r.sent_ms)
            if len(values) == self.window:
                break
        if not values:
            return delay_steps(self.initial, control_ms)
        values.sort()
        return delay_steps(values[min(len(values) - 1, int(self.q * len(values)))], control_ms)


def run_episode(link, method, policy, step, observation, state, initial_actions, start_ms, max_steps,
                control_ms=20.0, service_ms=10.0, s_min=4, predictor_spec=None, action_ranges=None,
                loss_timeout_ticks=None, warmup_ms=0.0, adopt="compatible", window=None,
                server_prefix=False, hold=0, early_backup=False, request_bytes=REQUEST_BYTES,
                cancel_rule="legacy", backpressure=False, server_block_frac=0.0, client_busy_ms=0.0,
                rate_kbps=None):
    """One episode. policy(observation, previous, d, end, tick) -> chunk; step(state, action) ->
    (observation, state, success, done). Returns a result dict.

    warmup_ms: before the episode starts (at start_ms), the method sends requests at
    its own cadence for this long, over the same trace, so that QUIC (RTT estimate,
    congestion window) and the delay predictor are in steady state, as for a robot
    that is always connected. Warm-up requests carry no observation, run no policy
    and are never executed; they are excluded from all statistics except that the
    predictor and transport keep their history.

    adopt: "compatible" (handoff rule: switch only to a reply whose guidance prefix
    was built on the executing chunk; keep others as a backup) or "newest" (switch to
    any unexpired reply newer than the executing chunk; a prefix built on another
    chunk is counted as stale_prefix and its cost is included in the outcome).

    Extensions (freshness without per-tick switching; "compatible" only):
    server_prefix: the server guides each chunk on the newest chunk it produced itself
      (shifted to the request's observation tick) when that is newer than the chunk the
      robot was executing at send time; replies arriving in order are then compatible.
    hold: a compatible reply is adopted only once the executing chunk has run `hold`
      ticks since it was adopted (the newest such reply waits as a candidate), so each chunk executes past its
      guided prefix instead of switching every tick.
    early_backup: an incompatible backup is used once the runway is at most the predicted
      delay + 1 ticks, not only when the executing chunk has run out."""
    if adopt not in ("compatible", "newest"):
        raise ValueError('adopt must be "compatible" or "newest"')
    # window: None (send every s_min ticks), an int (also at most that many requests
    # outstanding) or "adaptive" (same rule as isr.live_rtc.AdaptiveWindow: start 2,
    # +1 every 10 ticks without a give-up, halve on a give-up, within [1, 8]).
    from wireless_rtc.isr.live_rtc import AdaptiveWindow
    from wireless_rtc.isr.logic import CONGESTION
    adaptive = AdaptiveWindow() if window == "adaptive" else None
    given_up = set()
    mode = method
    horizon, action_dim = len(initial_actions), len(initial_actions[0])
    zero = [0.] * action_dim
    loss_timeout_ticks = loss_timeout_ticks or 4 * horizon
    flights = {}
    current = dict(tick=0)
    sim_state = dict(chunk=initial_actions, origin=0, backup=None,   # backup: (chunk, sent tick, d, rid)
                     candidate=None, adopted_at=0)                                 # compatible reply waiting for `hold`
    server_last = [None]                                             # (chunk, observation tick) newest served
    counts = dict(switches=0, backup_switches=0, inconsistent=0, expired_on_arrival=0,
                  mismatched_switches=0, seq_timeouts=0, stale_prefix=0, older_than_executing=0, held=0)
    d_errors = []

    def switch(chunk, sent, d, rid, outcome):
        age = current["tick"] - sent
        sim_state["chunk"], sim_state["origin"] = chunk, sent
        sim_state["adopted_at"] = current["tick"]
        # replies held for the previous chunk: older ones are useless, newer ones now
        # continue a chunk that is no longer executing (they become backups)
        cand = sim_state["candidate"]
        sim_state["candidate"] = None
        if cand is not None and cand[1] > sent:
            backup = sim_state["backup"]
            if backup is None or cand[1] > backup[1]:
                sim_state["backup"] = cand
        counts["mismatched_switches"] += age > d
        d_errors.append(age - d)
        flights[rid].update(outcome=outcome, adopted_tick=current["tick"])

    def on_reply(rid, tick, kind, result, now_ms):
        """Adoption (handoff rules): a reply whose guidance prefix was built on the
        executing chunk switches at once; an unexpired reply built on another chunk
        is kept as a backup (newest wins) and used only if the executing chunk runs out."""
        flight = flights[rid]
        if flight.get("warmup"):
            flight["outcome"] = "warmup"
            return False
        if kind == "busy":
            flight["outcome"] = "busy"
            return False
        age = current["tick"] - flight["sent"]
        if age >= horizon:
            counts["expired_on_arrival"] += 1
            flight["outcome"] = "expired_on_arrival"
            return False
        if adopt == "newest":
            if flight["sent"] <= sim_state["origin"]:
                counts["older_than_executing"] += 1
                flight["outcome"] = "older_than_executing"
                return False
            counts["stale_prefix"] += flight["base"] != sim_state["origin"]
            switch(result, flight["sent"], flight["d"], rid, "adopted")
            counts["switches"] += 1
            return True
        if flight["base"] != sim_state["origin"]:
            counts["inconsistent"] += 1
            flight["outcome"] = "inconsistent"
            backup = sim_state["backup"]
            if backup is None or flight["sent"] > backup[1]:
                sim_state["backup"] = (result, flight["sent"], flight["d"], rid)
            return False
        if hold and current["tick"] - sim_state["adopted_at"] < hold:
            cand = sim_state["candidate"]
            if cand is None or flight["sent"] > cand[1]:
                sim_state["candidate"] = (result, flight["sent"], flight["d"], rid)
                flight["outcome"] = "candidate"
            return False
        switch(result, flight["sent"], flight["d"], rid, "adopted")
        counts["switches"] += 1
        backup = sim_state["backup"]
        if backup is not None and backup[1] <= flight["sent"]:
            sim_state["backup"] = None
        return True

    late_warmup = [0]                           # warm-up requests served after the episode statistics started
    stats_started = [False]                     # set when the tick-0 baseline counts are taken

    def infer(payload):
        if payload is None:                     # warm-up request
            # Count only warm-up inferences after the baseline snapshot: those served while
            # advancing to tick 0 are already inside base_counts and must not be subtracted again.
            late_warmup[0] += stats_started[0]
            return None, REPLY_BYTES
        obs, previous, d, end, tick, request_id, raw_d = payload
        if server_prefix and server_last[0] is not None:
            s_chunk, s_tick = server_last[0]
            flight = flights[request_id]
            if s_tick > flight["base"] and 0 < tick - s_tick < horizon:
                offset_s = tick - s_tick
                end = horizon - offset_s
                previous = s_chunk[offset_s:] + [zero] * offset_s
                d = min(raw_d, end)        # the server's own chunk sets the runway
                flight.update(base=s_tick, d=d)
        chunk = policy(obs, previous, d, end, tick)
        server_last[0] = (chunk, tick)
        return chunk, REPLY_BYTES

    warm_ticks = int(round(warmup_ms / control_ms))
    ep = SimEndpoints(link, mode, infer=infer, on_reply=on_reply, service_ms=service_ms, horizon=horizon,
                      start_ms=start_ms - warm_ticks * control_ms, control_ms=control_ms)
    ep.keep_superseded_replies = server_prefix   # the next chunk continues the older reply
    ep.cancel_rule = cancel_rule                  # see SimEndpoints.send
    ep.server_block_frac = server_block_frac      # host processing model (calibration)
    ep.sim.rate_kbps = rate_kbps                  # bottleneck (K-pi0 uploads); None = unlimited
    from wireless_rtc.isr.live_quic import _upload_unsent
    predictor = Predictor(**(predictor_spec or {}))
    age_hist = [0] * (horizon + 1)      # index = observation age at execution; last = stall
    jumps = []
    previous_action, previous_empty, previous_origin = None, True, None
    last_sent, rid, solved, tick = -10**9, 0, False, -warm_ticks
    episode_requests = 0
    while tick < max_steps:
        t = start_ms + tick * control_ms
        current["tick"] = tick
        ep.advance(t)                          # replies arriving by this tick boundary
        if client_busy_ms > 0 and tick >= 0:   # control loop: physics step and encoding, [t, t + busy)
            ep.sim.busy_from[0], ep.sim.busy_until[0] = t / 1000, (t + client_busy_ms) / 1000
        ep.tick(tick)                          # FIS: cancel expired requests
        backup = sim_state["backup"]
        if backup is not None and tick - backup[1] >= horizon:
            sim_state["backup"] = backup = None
        cand = sim_state["candidate"]
        if cand is not None and tick - cand[1] >= horizon:
            sim_state["candidate"] = cand = None
        if cand is not None and tick - sim_state["adopted_at"] >= hold and cand[1] > sim_state["origin"]:
            switch(cand[0], cand[1], cand[2], cand[3], "adopted")             # held long enough
            counts["switches"] += 1
            backup = sim_state["backup"]
            if backup is not None and backup[1] <= cand[1]:
                sim_state["backup"] = None
        backup = sim_state["backup"]
        need = horizon
        if early_backup and backup is not None:
            need = horizon - 1 - predictor.steps(ep.book, t, control_ms)
        if backup is not None and tick - sim_state["origin"] >= need and backup[1] > sim_state["origin"]:
            switch(backup[0], backup[1], backup[2], backup[3], "backup_adopted")   # chunk exhausted: use the backup
            counts["backup_switches"] += 1
            sim_state["backup"] = None
        chunk, origin = sim_state["chunk"], sim_state["origin"]
        offset = tick - origin
        runway = max(0, horizon - offset)
        if mode == "seq":
            for r in ep.book.live():
                if tick - flights[r.request_id]["sent"] > loss_timeout_ticks:
                    r.state, r.reason = "lost", "seq_timeout"
                    counts["seq_timeouts"] += 1
            send = not ep.book.live() and tick >= last_sent + s_min
        else:
            send = tick >= last_sent + s_min
            if window is not None:
                outstanding = [r for r in ep.book.live() if not flights[r.request_id].get("warmup")
                               and tick - flights[r.request_id]["sent"] < horizon]
                for r in ep.book.requests.values():   # give-ups: unanswered for H ticks
                    f = flights.get(r.request_id)
                    if (f and not f.get("warmup") and r.request_id not in given_up and r.reply_ms is None
                            and tick - f["sent"] >= horizon):
                        given_up.add(r.request_id)
                        if adaptive is not None and tick >= 0:
                            adaptive.give_up()
                    elif (f and not f.get("warmup") and r.request_id not in given_up and r.state == "cancelled"
                          and r.reason in CONGESTION and cancel_rule != "legacy"):   # as live_rtc
                        given_up.add(r.request_id)
                        if adaptive is not None and tick >= 0:
                            adaptive.give_up()
                if adaptive is not None:
                    adaptive.update(tick)
                limit = adaptive.window if adaptive is not None else int(window)
                send = send and len(outstanding) < limit
                if send and backpressure and any(
                        r.stream_id is not None and not flights[r.request_id].get("warmup")
                        and _upload_unsent(ep.sim.client(), r.stream_id) for r in ep.book.live()):
                    # an earlier upload has not left yet: the path is slower than our rate;
                    # send the newest observation when it has, instead of queueing behind it
                    send = False
                    counts["held"] += 1
        if tick == 0:                          # episode starts: statistics from here on
            base_counts, base_transport = dict(ep.counts), ep.transport_stats()
            stats_started[0] = True
        if send and tick < 0:                  # warm-up request: network only
            rid += 1
            flights[rid] = dict(sent=tick, base=None, d=0, warmup=True)
            predictor.sent(rid)
            ep.send(rid, tick, None, request_bytes)
            last_sent = tick
        elif send:
            raw_d = predictor.steps(ep.book, t, control_ms)
            d = min(raw_d, runway)
            previous = chunk[offset:] + [zero] * (horizon - runway) if runway else [zero] * horizon
            rid += 1
            episode_requests += 1
            flights[rid] = dict(sent=tick, base=origin, d=d)
            predictor.sent(rid)
            ep.send(rid, tick, (observation, previous, d, runway, tick, rid, raw_d), request_bytes)
            last_sent = tick
        if tick < 0:
            tick += 1
            continue
        empty = not 0 <= offset < horizon
        action = zero if empty else list(chunk[offset])
        age_hist[horizon if empty else offset] += 1
        switched = previous_action is not None and not previous_empty and not empty and previous_origin != origin
        if switched and action_ranges is not None:
            parts = [(a - b) / span for a, b, span in zip(action, previous_action, action_ranges) if span > 0]
            if parts:
                jumps.append(math.sqrt(sum(x * x for x in parts)))
        observation, state, success, done = step(state, action)
        solved = solved or success
        previous_action, previous_empty, previous_origin = action, empty, origin
        tick += 1
        if done:
            break
    states = {}
    for r in ep.book.requests.values():
        if flights[r.request_id].get("warmup"):
            continue
        key = r.state + (f":{r.reason}" if r.reason else "")
        states[key] = states.get(key, 0) + 1
    episode_flights = {k: f for k, f in flights.items() if not f.get("warmup")}
    replies = reply_records(episode_flights, ep, start_ms, control_ms)
    adopted = [r for r in replies if r["outcome"] in ("adopted", "backup_adopted")]
    executed = sum(age_hist[:-1])
    since = lambda key: ep.counts.get(key, 0) - base_counts.get(key, 0)
    transport = {k: v - base_transport[k] for k, v in ep.transport_stats().items()}
    return dict(success=bool(solved), steps=tick, stall_ticks=age_hist[horizon], age_hist=age_hist,
                exec_age_mean_ticks=(sum(i * n for i, n in enumerate(age_hist[:-1])) / executed) if executed else None,
                adopted_replies=len(adopted),
                reply_age_mean_ms=(sum(r["age_ms"] for r in adopted) / len(adopted)) if adopted else None,
                requests=episode_requests, inferences=since("inferences") - late_warmup[0],
                wasted_inferences=since("inferences") - late_warmup[0] - counts["switches"] - counts["backup_switches"],
                server_busy=since("server_busy"), server_stale=since("server_stale"),
                request_states=states, d_errors=d_errors, jumps=jumps, replies=replies,
                **counts, **transport)


REPLY_FIELDS = ("request_id", "obs_tick", "outcome", "sent_ms", "server_arrival_ms", "server_decision",
                "infer_start_ms", "reply_sent_ms", "client_arrival_ms", "adopted_tick", "latency_ms", "age_ms",
                "upload_ms", "server_wait_ms", "inference_ms", "download_ms", "client_wait_ms")


def reply_records(flights, ep, start_ms, control_ms):
    """One record per request: what happened to it and where its age came from.

    age_ms (adopted replies): adoption time (tick boundary) - observation time.
    It splits into upload (transport incl. retransmissions) + server wait +
    inference + download (incl. retransmissions) + client wait (arrival to the
    next tick boundary). latency_ms: reply arrival - observation time. Times are
    ms after the episode start."""
    out = []
    for rid, f in flights.items():
        tm = ep.timing.get(rid, {})
        req = ep.book.requests.get(rid)
        outcome = f.get("outcome")
        if outcome is None:
            if req is None:
                outcome = "unknown"
            elif req.state in ("cancelled", "server_cancelled", "lost"):
                outcome = f"{req.state}:{req.reason}"
            elif "client_arrival" in tm:
                outcome = "reply_after_cancel"
            else:
                outcome = "unanswered"
        rel = lambda key: (tm[key] - start_ms) if key in tm else None
        sent = f["sent"] * control_ms
        row = dict(request_id=rid, obs_tick=f["sent"], outcome=outcome, sent_ms=sent,
                   server_arrival_ms=rel("server_arrival"), server_decision=tm.get("server_decision"),
                   infer_start_ms=rel("infer_start"), reply_sent_ms=rel("reply_sent"),
                   client_arrival_ms=rel("client_arrival"), adopted_tick=f.get("adopted_tick"),
                   latency_ms=None, age_ms=None, upload_ms=None, server_wait_ms=None, inference_ms=None,
                   download_ms=None, client_wait_ms=None)
        if row["client_arrival_ms"] is not None:
            row["latency_ms"] = row["client_arrival_ms"] - sent
        if row["server_arrival_ms"] is not None:
            row["upload_ms"] = row["server_arrival_ms"] - sent
        if row["infer_start_ms"] is not None:
            row["server_wait_ms"] = row["infer_start_ms"] - row["server_arrival_ms"]
            if row["reply_sent_ms"] is not None:
                row["inference_ms"] = row["reply_sent_ms"] - row["infer_start_ms"]
        if row["reply_sent_ms"] is not None and row["client_arrival_ms"] is not None:
            row["download_ms"] = row["client_arrival_ms"] - row["reply_sent_ms"]
        if row["adopted_tick"] is not None:
            adopted_ms = row["adopted_tick"] * control_ms
            row["age_ms"] = adopted_ms - sent
            if row["client_arrival_ms"] is not None:
                row["client_wait_ms"] = adopted_ms - row["client_arrival_ms"]
        out.append(row)
    return out


# ------------------------------------------------------------------ experiment

def episode_offsets(duration_ms, episodes, episode_ms, stride_ms):
    """Trace offsets of the trials. episodes="all": one trial every stride_ms over the
    whole trace (each window used once); an integer n: n trials, wrapping around."""
    span = duration_ms - episode_ms
    if span <= 0:
        raise ValueError("Trace is shorter than one episode")
    if episodes == "all":
        return [e * stride_ms for e in range(int(span // stride_ms) + 1)]
    return [(e * stride_ms) % span for e in range(episodes)]


class RandomLossLink:
    """A recorded trace plus independent random packet loss (each datagram, each
    direction, dropped with probability `loss`). Isolates the per-packet loss and
    retransmission case that FIS targets. The random stream is seeded per episode
    and identical for every method; methods send different packets, so the
    realised losses are statistically, not packet-for-packet, the same."""

    def __init__(self, link, loss, seed):
        import random
        self.link, self.loss = link, loss
        self.rng = random.Random(seed)

    def fate(self, direction, t_ms):
        delay = self.link.fate(direction, t_ms)
        if delay is None or self.rng.random() < self.loss:
            return None
        return delay


class BurstLossLink:
    """A recorded trace plus bursty loss (Gilbert model, per datagram and direction):
    in the bad state every datagram is lost. mean_burst is the mean number of
    consecutive lost datagrams; the long-run loss rate is `loss`."""

    def __init__(self, link, loss, mean_burst, seed):
        import random
        self.link = link
        self.rng = random.Random(seed)
        self.p_bg = 1.0 / mean_burst
        self.p_gb = loss * self.p_bg / (1.0 - loss)
        self.bad = {"up": False, "down": False}

    def fate(self, direction, t_ms):
        bad = self.bad[direction]
        bad = (self.rng.random() >= self.p_bg) if bad else (self.rng.random() < self.p_gb)
        self.bad[direction] = bad
        delay = self.link.fate(direction, t_ms)
        return None if (bad or delay is None) else delay


class TimeBurstLossLink:
    """A recorded trace plus bursty outages defined in TIME, not in datagrams: a
    Gilbert chain over 5 ms slots per direction; in the bad state every datagram is lost.
    mean_burst_ms is the mean outage length, `loss` the long-run fraction of time in
    outage. Unlike BurstLossLink (bursts counted in datagrams, so a method that sends
    more packets leaves an outage sooner in time), every method meets the same outages
    at the same times: the chain is a function of the seed and the time only."""

    SLOT_MS = 5.0

    def __init__(self, link, loss, mean_burst_ms, seed):
        import random
        if not 0.0 < loss < 1.0 or mean_burst_ms <= 0:
            raise ValueError("time-based bursts need 0 < random_loss < 1 and burst_ms > 0")
        self.link = link
        self.p_bg = min(1.0, self.SLOT_MS / mean_burst_ms)
        self.p_gb = loss * self.p_bg / (1.0 - loss)
        self.rng = {d: random.Random(hash_seed(seed, d)) for d in ("up", "down")}
        self.states = {"up": [], "down": []}

    def bad(self, direction, t_ms):
        slot = max(0, int(t_ms // self.SLOT_MS))
        states, rng = self.states[direction], self.rng[direction]
        while len(states) <= slot:
            prev = states[-1] if states else False
            states.append((rng.random() >= self.p_bg) if prev else (rng.random() < self.p_gb))
        return states[slot]

    def fate(self, direction, t_ms):
        delay = self.link.fate(direction, t_ms)
        return None if (delay is None or self.bad(direction, t_ms)) else delay


def make_link(trace_link, cond, seed):
    if cond.get("burst_ms"):
        return TimeBurstLossLink(trace_link, cond["random_loss"], cond["burst_ms"], seed)
    if cond.get("burst"):
        return BurstLossLink(trace_link, cond["random_loss"], cond["burst"], seed)
    if cond["random_loss"] > 0:
        return RandomLossLink(trace_link, cond["random_loss"], seed)
    return trace_link


def hash_seed(*parts):
    """Deterministic 32-bit seed (Python's hash() of a str changes between processes)."""
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def live_episode_starts(run_dir, control_ms=20.0):
    """Alignment with a live session (isr.live_rtc run): {(task, method, episode): start ms}
    in the time base of the session's own packet trace (run_dir/packet_trace, loaded by
    TraceLink: 0 = the first uplink datagram). The start is the first request's send time
    minus its tick, both on the laptop's clock."""
    run_dir = Path(run_dir)
    t0 = None
    with open(run_dir / "packet_trace" / "packets_up.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["flow"] == "1" and r["fragment"] == "0":
                t = int(r["send_ns"])
                t0 = t if t0 is None else min(t0, t)
    starts = {}
    with open(run_dir / "requests.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("wall_ns"):
                continue
            k = (r["task"], r["method"], int(r["episode"]))
            start = (int(r["wall_ns"]) - t0) / 1e6 - int(r["tick"]) * control_ms
            starts[k] = min(starts.get(k, start), start)
    return starts


def conditions_of(config):
    """{name: {"trace": path, "random_loss": p}}; a plain "traces" map means no added loss."""
    if "conditions" in config:
        return {name: dict(trace=c["trace"], random_loss=c.get("random_loss", 0.0), methods=c.get("methods"),
                           burst=c.get("burst"), burst_ms=c.get("burst_ms"),
                           extra_one_way_ms=c.get("extra_one_way_ms", 0.0),
                           max_outage_ms=c.get("max_outage_ms"), live_run=c.get("live_run"),
                           rate_kbps=c.get("rate_kbps"))
                for name, c in config["conditions"].items()}
    return {name: dict(trace=path, random_loss=0.0, methods=None, burst=None, extra_one_way_ms=0.0,
                      max_outage_ms=None, live_run=None)
            for name, path in config["traces"].items()}


def validate_config(config):
    for key in ("tasks", "checkpoint_dir", "seed", "episodes", "methods"):
        if key not in config:
            raise ValueError(f"Missing config key: {key}")
    if "conditions" not in config and "traces" not in config:
        raise ValueError("Config needs 'conditions' (or 'traces')")
    for name, c in conditions_of(config).items():
        if not 0 <= c["random_loss"] < 1:
            raise ValueError(f"Condition {name}: random_loss must be in [0, 1)")
        unknown = [m for m in (c["methods"] or []) if m not in config["methods"]]
        if unknown:
            raise ValueError(f"Condition {name}: unknown methods {unknown}")
    if any(t not in TASKS for t in config["tasks"]):
        raise ValueError("Unknown task in config")
    if config["episodes"] != "all" and (type(config["episodes"]) is not int or config["episodes"] < 1):
        raise ValueError('episodes must be a positive integer or "all"')
    for name, spec in config["methods"].items():
        if spec.get("mode") not in METHOD_MODES:
            raise ValueError(f"Method {name}: mode must be one of {METHOD_MODES}")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


ROW_JSON = ("age_hist", "request_states", "d_errors", "jumps")


def write_rows(path, rows):
    if not rows:
        return
    out = [{k: (json.dumps(v) if k in ROW_JSON else v) for k, v in r.items()} for r in rows]
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


AGE_PARTS = ("upload_ms", "server_wait_ms", "inference_ms", "download_ms", "client_wait_ms")
SEVERE_EXCESS_MS = 40.0


class ReplyStats:
    """Accumulates reply ages per (condition, method, task) while replies.csv is written."""

    def __init__(self, base_latency_ms):
        self.base = base_latency_ms          # condition -> minimum RTT + inference time
        self.groups = {}

    def add(self, key, replies):
        g = self.groups.setdefault(key, dict(age=[], latency=[], **{p: [] for p in AGE_PARTS}))
        for r in replies:
            if r["outcome"] in ("adopted", "backup_adopted"):
                g["age"].append(r["age_ms"])
                for p in AGE_PARTS:
                    if r[p] is not None:
                        g[p].append(r[p])
            if r["latency_ms"] is not None and r["server_decision"] == "accept":
                g["latency"].append(r["latency_ms"])

    def summary(self, key):
        g = self.groups.get(key)
        if not g:
            return {}
        q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else None
        mean = lambda v: sum(v) / len(v) if v else None
        base = self.base[key[0]]
        out = dict(adopted_replies=len(g["age"]), reply_age_p50_ms=q(g["age"], .5),
                   reply_age_p95_ms=q(g["age"], .95), reply_age_p99_ms=q(g["age"], .99),
                   reply_age_mean_ms=mean(g["age"]),
                   severe_late_reply_pct=100 * sum(1 for x in g["latency"] if x - base > SEVERE_EXCESS_MS)
                   / max(1, len(g["latency"])))
        for p in AGE_PARTS:
            out[f"{p[:-3]}_mean_ms"] = mean(g[p])
            out[f"{p[:-3]}_p95_ms"] = q(g[p], .95)
        return out


def summarize(rows, reply_stats=None):
    groups = {}
    for r in rows:
        groups.setdefault((r["trace"], r["method"], r["task"]), []).append(r)
    out = []
    for (trace, method, task), items in sorted(groups.items()):
        ticks = sum(r["steps"] for r in items)
        hist = [sum(r["age_hist"][i] for r in items) for i in range(len(items[0]["age_hist"]))]
        executed = sum(hist[:-1])
        ages = [i for i, n in enumerate(hist[:-1]) for _ in range(n)]
        q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))] if v else None
        d_err = sorted(e for r in items for e in r["d_errors"])
        out.append(dict(
            trace=trace, method=method, task=task, episodes=len(items),
            successes=sum(r["success"] for r in items), solve_rate=sum(r["success"] for r in items) / len(items),
            stall_pct=100 * sum(r["stall_ticks"] for r in items) / ticks,
            age_mean_ticks=sum(ages) / executed if executed else None,
            age_p95_ticks=q(ages, .95), age_p99_ticks=q(ages, .99),
            requests_per_s=sum(r["requests"] for r in items) / (ticks * 0.02),
            busy_pct=100 * sum(r["server_busy"] for r in items) / max(1, sum(r["requests"] for r in items)),
            wasted_inference_pct=100 * sum(r["wasted_inferences"] for r in items) / max(1, sum(r["inferences"] for r in items)),
            inconsistent=sum(r["inconsistent"] for r in items),
            backup_switches=sum(r["backup_switches"] for r in items),
            stale_prefix_pct=100 * sum(r["stale_prefix"] for r in items) / max(1, sum(r["switches"] for r in items)),
            switches=sum(r["switches"] for r in items),
            d_underestimate_pct=100 * sum(1 for e in d_err if e > 0) / max(1, len(d_err)),
            d_error_mean_ticks=sum(d_err) / len(d_err) if d_err else None,
            bytes_up_per_s=sum(r["bytes_up"] for r in items) / (ticks * 0.02),
            **(reply_stats.summary((trace, method, task)) if reply_stats else {})))
    return out


def append_replies(path, key, episode, replies):
    new = not Path(path).exists()
    with Path(path).open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(("condition", "method", "task", "episode") + REPLY_FIELDS)
        for r in replies:
            w.writerow(key + (episode,) + tuple("" if r[k] is None else r[k] for k in REPLY_FIELDS))


def run(config, config_path, output):
    validate_config(config)
    from wireless_rtc.simulation.kinetix import KinetixPolicy
    base = (Path(config_path).parent / config.get("base_dir", ".")).resolve()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    conditions = conditions_of(config)
    traces, links = {}, {}
    for name, c in conditions.items():
        key = (c["trace"], c["extra_one_way_ms"], c["max_outage_ms"])
        if key not in links:
            links[key] = TraceLink(base / c["trace"], extra_one_way_ms=c["extra_one_way_ms"],
                                   max_outage_ms=c["max_outage_ms"], sparse=bool(c.get("live_run")))
        traces.setdefault(c["trace"], links[key] if c["extra_one_way_ms"] == 0 else TraceLink(base / c["trace"]))
    service_ms = config.get("service_ms", 10.0)
    manifest = dict(kind="isr_trace_simulation", label=LABEL, config=config, status="running",
                    traces={path: dict(stats=link.stats(),
                                       sha256_up=_sha256(base / path / "packets_up.csv"),
                                       sha256_down=_sha256(base / path / "packets_down.csv"))
                            for path, link in traces.items()},
                    severe_late_reply="reply latency more than "
                                      f"{SEVERE_EXCESS_MS:.0f} ms above the trace's median minimum RTT + inference")
    save = lambda: (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save()
    control_ms = config.get("control_ms", 20.0)
    warmup_ms = config.get("warmup_s", 0.0) * 1000
    reply_stats = ReplyStats({name: traces[c["trace"]].stats()["base_rtt_ms"]["p50"] + 2 * c["extra_one_way_ms"]
                              + service_ms for name, c in conditions.items()})
    rows, started = [], time.time()
    try:
        for task in config["tasks"]:
            backend = KinetixPolicy(str(task_checkpoint(base / config["checkpoint_dir"], task)), TASKS[task], config["seed"])
            jax, jnp, np = backend.jax, backend.jnp, backend.np
            space = backend.env.action_space(backend.params)
            action_ranges = np.asarray(space.high - space.low).tolist()
            max_steps = int(backend.params.max_timesteps)
            manifest.setdefault("tasks", {})[task] = dict(checkpoint_sha256=backend.checkpoint_sha256,
                                                         horizon=backend.horizon, max_steps=max_steps)
            save()
            for trace_name, cond in conditions.items():
                trace_link = links[(cond["trace"], cond["extra_one_way_ms"], cond["max_outage_ms"])]
                offsets = episode_offsets(trace_link.duration_ms, config["episodes"],
                                          max_steps * control_ms + 2000 + warmup_ms,
                                          config.get("offset_stride_s", 7.919) * 1000)
                starts = live_episode_starts(base / cond["live_run"], control_ms) if cond.get("live_run") else None
                for method, spec in config["methods"].items():
                    if cond["methods"] is not None and method not in cond["methods"]:
                        continue                          # this condition runs a subset of the methods
                    if starts is not None:
                        # replay each live episode at the trace time where it actually ran
                        live_name = spec.get("live_method", method)
                        mine = {e: t for (tk, m, e), t in starts.items() if tk == task and m == live_name}
                        offsets = [max(0.0, mine[e] - 1000.0 - warmup_ms) if e in mine else None
                                   for e in range(max(mine) + 1 if mine else 0)]
                        if config.get("episodes") not in (None, "all"):
                            offsets = offsets[:int(config["episodes"])]
                    for episode in range(len(offsets)):
                        if offsets[episode] is None:
                            continue
                        seed = (config["seed"] + episode) % 2**32
                        link = make_link(trace_link, cond, hash_seed(seed, trace_name))
                        key = jax.random.key(seed)
                        obs, state = backend.reset(key)
                        initial = backend.initialize(dict(observation=np.asarray(obs).tolist(), seed=seed))
                        env_key = jax.random.fold_in(key, 1)
                        infer_key = jax.random.fold_in(key, 2)

                        def policy(observation, previous, d, end, tick):
                            # same observation tick -> same sampling key for every method
                            backend.rng = jax.random.fold_in(infer_key, tick)
                            return backend.infer(dict(observation=observation, previous_actions=previous,
                                                      predicted_steps=d, overlap_steps=end,
                                                      observation_tick=tick, method="wireless_rtc"))["actions"]

                        def step(state, action):
                            nonlocal env_key
                            env_key, step_key = jax.random.split(env_key)
                            obs, state, reward, done, info = backend.step(step_key, state, jnp.asarray(action))
                            return np.asarray(obs).tolist(), state, bool(info.get("success", reward > 0)), bool(done)

                        result = run_episode(link, spec["mode"], policy, step, np.asarray(obs).tolist(), state,
                                             initial["actions"], offsets[episode] + 1000.0 + warmup_ms, max_steps,
                                             control_ms=control_ms, service_ms=service_ms,
                                             s_min=spec.get("s_min", 4), predictor_spec=spec.get("predictor"),
                                             action_ranges=action_ranges, warmup_ms=warmup_ms,
                                             adopt=spec.get("adopt", "compatible"), window=spec.get("window"),
                                             server_prefix=spec.get("server_prefix", False),
                                             hold=spec.get("hold", 0), early_backup=spec.get("early_backup", False),
                                             request_bytes=int(config.get("request_bytes", REQUEST_BYTES)),
                                             cancel_rule=spec.get("cancel_rule", "legacy"),
                                             backpressure=spec.get("backpressure", False),
                                             server_block_frac=config.get("server_block_frac", 0.0),
                                             client_busy_ms=config.get("client_busy_ms", 0.0),
                                             rate_kbps=cond.get("rate_kbps"))
                        replies = result.pop("replies")
                        append_replies(output / "replies.csv", (trace_name, method, task), episode, replies)
                        reply_stats.add((trace_name, method, task), replies)
                        rows.append(dict(task=task, trace=trace_name, method=method, episode=episode, seed=seed,
                                         trace_offset_ms=offsets[episode], **result))
                    done = [r for r in rows if (r["task"], r["trace"], r["method"]) == (task, trace_name, method)]
                    print(f"[{time.time() - started:7.0f}s] {task} {trace_name} {method}: "
                          f"solve {sum(r['success'] for r in done)}/{len(done)}, "
                          f"stall {100 * sum(r['stall_ticks'] for r in done) / sum(r['steps'] for r in done):.2f}%",
                          flush=True)
                    write_rows(output / "episodes.csv", rows)
        summary = summarize(rows, reply_stats)
        write_rows(output / "summary.csv", summary)
        manifest["status"] = "completed"
        return summary
    except BaseException as exc:
        manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                        error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["elapsed_s"] = time.time() - started
        save()


INT_FIELDS = ("episode", "seed", "steps", "stall_ticks", "requests", "inferences", "wasted_inferences",
              "server_busy", "server_stale", "switches", "backup_switches", "inconsistent", "expired_on_arrival",
              "mismatched_switches", "seq_timeouts", "datagrams_up", "datagrams_down", "dropped_up",
              "dropped_down", "bytes_up", "bytes_down", "adopted_replies",
              "stale_prefix", "older_than_executing")


def read_rows(run_dir):
    rows = []
    with (Path(run_dir) / "episodes.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r = {k: (json.loads(v) if k in ROW_JSON else int(v) if k in INT_FIELDS else v) for k, v in r.items()}
            r["success"] = r["success"] == "True"
            rows.append(r)
    return rows


NUMERIC_REPLY = {"request_id", "obs_tick", "sent_ms", "server_arrival_ms", "infer_start_ms", "reply_sent_ms",
                 "client_arrival_ms", "adopted_tick", "latency_ms", "age_ms", "upload_ms", "server_wait_ms",
                 "inference_ms", "download_ms", "client_wait_ms"}


def merge(run_dirs, output):
    """Summarise several completed runs (e.g. one process per task) together."""
    rows, configs, bases = [], [], {}
    for d in run_dirs:
        m = json.loads((Path(d) / "manifest.json").read_text(encoding="utf-8"))
        if m.get("status") != "completed":
            raise ValueError(f"Run is not completed: {d}")
        configs.append({k: v for k, v in m["config"].items() if k not in ("tasks", "methods", "traces", "conditions")})
        for name, c in conditions_of(m["config"]).items():
            bases[name] = (m["traces"][c["trace"]]["stats"]["base_rtt_ms"]["p50"] + 2 * c["extra_one_way_ms"]
                           + m["config"].get("service_ms", 10.0))
        rows += read_rows(d)
    if any(c != configs[0] for c in configs):
        raise ValueError("Runs were made with different settings (seed, episodes, timing); not merged")
    stats = ReplyStats(bases)
    for d in run_dirs:
        with (Path(d) / "replies.csv").open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r = {k: (float(v) if k in NUMERIC_REPLY and v != "" else (None if v == "" else v)) for k, v in r.items()}
                stats.add((r["condition"], r["method"], r["task"]), [r])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    summary = summarize(rows, stats)
    write_rows(output / "summary.csv", summary)
    (output / "manifest.json").write_text(json.dumps(dict(kind="isr_trace_simulation_merge", label=LABEL,
                                                          runs=[str(Path(d)) for d in run_dirs]), indent=2),
                                          encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config")
    parser.add_argument("--merge", nargs="+", metavar="RUN_DIR", help="Summarise completed runs together")
    parser.add_argument("--episodes", type=int, help="Override: this many trials (default from config)")
    parser.add_argument("--offset-stride-s", type=float, help="Override the spacing of trial start points")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--traces", "--conditions", dest="traces", nargs="+",
                        help="Run only these configured conditions")
    parser.add_argument("--methods", nargs="+", help="Run only these configured methods")
    add_output_arguments(parser)
    args = parser.parse_args(argv)
    args.command = "isr-sim"
    if args.merge:
        output = resolve_output(args)
        print(f"Output: {output}", flush=True)
        for row in merge(args.merge, output):
            print(json.dumps(row), flush=True)
        return
    if not args.config:
        parser.error("--config is required unless --merge is given")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.episodes is not None:
        config["episodes"] = args.episodes
    if args.offset_stride_s is not None:
        config["offset_stride_s"] = args.offset_stride_s
    cond_key = "conditions" if "conditions" in config else "traces"
    for key, value in (("tasks", args.tasks), (cond_key, args.traces), ("methods", args.methods)):
        if value:
            if isinstance(config[key], dict):
                missing = [v for v in value if v not in config[key]]
                config[key] = {k: v for k, v in config[key].items() if k in value}
            else:
                missing = [v for v in value if v not in config[key]]
                config[key] = [v for v in config[key] if v in value]
            if missing:
                parser.error(f"--{key} not in config: {missing}")
    output = resolve_output(args)
    print(f"Output: {output}", flush=True)
    for row in run(config, args.config, output):
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
