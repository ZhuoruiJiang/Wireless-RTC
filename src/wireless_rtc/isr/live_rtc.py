"""Live RTC over QUIC: Kinetix on the laptop, the policy on a remote server, real Wi-Fi.

This is the task-level field test. Every episode runs the real control loop
(20 ms ticks, chunks of H = 8) against the real policy over the real network, so
bandwidth, queueing, Wi-Fi power saving and the feedback of our own traffic are all
included (none of them is in the trace-driven simulators).

Methods (configs/live_rtc.json):
  seq  one request in flight, a new one at most every s_min ticks after the previous
       was sent; one shared QUIC stream (TCP-like), no cancellation. s_min = 1 is the
       tuned serial baseline.
  fis  freshness-first independent streams (docs/isr_design.md): a stream per
       request; superseded and expired requests and replies are cancelled
       (isr.logic.ClientBook / ServerBook). Sends the newest observation every s_min
       ticks while fewer than W requests are outstanding; W is fixed or "adaptive":
       start at 2, +1 every 10 ticks without a give-up, halve on any give-up (a
       request outstanding for H ticks), within [1, 8].
Both adopt the newest unexpired reply that is newer than the executing chunk.

Server: one inference slot, busy rejection, no queue (isr.logic.ServerBook); the
policy runs in a worker thread. Control operations (describe, select_task,
initialize) use their own reliable streams on the same connection.

Run:
  server:  python -m wireless_rtc.isr.live_rtc serve --host 0.0.0.0 --port 4434 --checkpoint-dir checkpoints/24/policies
  client:  python -m wireless_rtc.isr.live_rtc run --server HOST --port 4434 --config configs/live_rtc.json --setting weak --tag weak-hallway
"""
import argparse
import asyncio
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
import csv
import hashlib
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import queue
import ssl
import struct
import threading
import time

from aioquic.asyncio import QuicConnectionProtocol, connect, serve
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.events import (ConnectionTerminated, ProtocolNegotiated, StopSendingReceived,
                                 StreamDataReceived, StreamReset)

from wireless_rtc.client.schedule import delay_steps
from wireless_rtc.isr.logic import CONGESTION, ClientBook, ServerBook, REASONS, STALE_AT_SERVER, SUPERSEDED
from wireless_rtc.isr.live_quic import _sender_finished, _upload_unsent, run_precise, self_signed
from wireless_rtc.network.packet_trace import Clock

# Wall-clock ns that advance with perf_counter: WALL.now() on Windows / Python 3.11
# (GetSystemTimeAsFileTime) can tick in 15.6 ms steps, too coarse for packet traces.
WALL = Clock()

# "or" is the client side of the shared-stream protocol with more than one request in flight;
# the server treats it exactly like "seq".
ALPN = {"seq": "wrtc-rtc-seq", "or": "wrtc-rtc-seq", "fis": "wrtc-rtc-fis"}
BOOK_MODE = {"seq": "or", "or": "or", "fis": "fis"}   # seq shares one reliable stream, like OR
MODE_OF_ALPN = {"wrtc-rtc-seq": "seq", "wrtc-rtc-fis": "fis"}
HEADER = struct.Struct("!BIiQ")                   # kind, request_id, tick, send_ns
REQUEST, REPLY, BUSY, CONTROL, CONTROL_REPLY = 1, 2, 3, 4, 5
CONTROL_MS = 20.0
LABEL = "LIVE remote RTC over QUIC on real Wi-Fi (Kinetix simulated on the laptop)"


def pack(kind, request_id, tick, obj=None):
    body = HEADER.pack(kind, request_id, tick, WALL.now())
    if obj is not None:
        body += json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return struct.pack("!I", len(body)) + body


def unpack_frames(buffer):
    """Pop complete frames from a bytearray: list of (kind, request_id, tick, send_ns, obj)."""
    out = []
    while len(buffer) >= 4:
        length = struct.unpack_from("!I", buffer)[0]
        if len(buffer) < 4 + length:
            break
        kind, rid, tick, send_ns = HEADER.unpack_from(buffer, 4)
        raw = bytes(buffer[4 + HEADER.size:4 + length])
        out.append((kind, rid, tick, send_ns, json.loads(raw) if raw else None))
        del buffer[:4 + length]
    return out


# ============================================================================ server

class RtcServerProtocol(QuicConnectionProtocol):
    registry = None                                # PolicyRegistry (or a test double)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy")
    keys = {}                                      # task -> per-episode inference key (jax)
    datagram_log = None                            # DatagramLog of every datagram (set by serve_rtc)
    min_infer_ms = 0.0                             # K-pi0: inference padded to at least this
    request_log = []                               # every request received, all connections (diagnostics)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode, self.book = None, None
        self.buffers = defaultdict(bytearray)
        self.stream_of, self.dead = {}, set()
        self.rid_of_stream = {}        # O(1) lookup on STOP_SENDING (cleared every episode)

    def quic_event_received(self, event):
        if isinstance(event, ProtocolNegotiated):
            self.mode = MODE_OF_ALPN.get(event.alpn_protocol, "seq")
            self.book = ServerBook(BOOK_MODE[self.mode])
        elif isinstance(event, StreamDataReceived):
            buffer = self.buffers[event.stream_id]
            buffer.extend(event.data)
            for kind, rid, tick, _, obj in unpack_frames(buffer):
                if kind == CONTROL:
                    self._control(event.stream_id, rid, obj)
                elif kind == REQUEST:
                    self._request(event.stream_id, rid, tick, obj, WALL.now())
            if event.end_stream:
                self.buffers.pop(event.stream_id, None)
        elif isinstance(event, StreamReset):
            self.dead.add(event.stream_id)
            self.buffers.pop(event.stream_id, None)
        elif isinstance(event, StopSendingReceived):
            self.dead.add(event.stream_id)
            rid = self.rid_of_stream.get(event.stream_id)
            if rid is not None and self.book is not None:
                self.book.reply_delivered(rid)
            # Close our sending side (fis: a cancelled request; seq: the client closing an
            # episode's shared stream), so the stream is discarded and its credit returns.
            self._reset(event.stream_id, event.error_code)

    def _reset(self, stream_id, code):
        try:
            self._quic.reset_stream(stream_id, code)
        except Exception:
            pass
        self.transmit()

    def _send(self, stream_id, data, end):
        try:
            self._quic.send_stream_data(stream_id, data, end_stream=end)
        except Exception:
            pass
        self.transmit()

    def _control(self, stream_id, rid, obj):
        loop = asyncio.get_running_loop()
        fresh = True
        if obj.get("operation") == "initialize":
            # Reset at once, not when initialize has run on the shared executor: a late
            # request of the previous episode arriving in between must already be dropped.
            # Epochs increase; an initialize not newer than the current one is a delayed
            # duplicate of a retried attempt and must not reset an episode in progress.
            epoch, current = obj.get("epoch"), getattr(self, "epoch", None)
            fresh = epoch is None or current is None or epoch > current
            if fresh:
                self.epoch = epoch
                for other in list(self.book.sending):
                    self._reset(self.stream_of.get(other, -1), SUPERSEDED)
                self.stream_of.clear()       # earlier episodes' requests: keep the maps bounded
                self.rid_of_stream.clear()
                self.book = ServerBook(BOOK_MODE[self.mode])
                self.last_chunk = None

        def work():
            op = obj.get("operation")
            if op == "describe":
                return dict(self.registry.describe(), min_infer_ms=self.min_infer_ms)
            if op == "select_task":
                return self.registry.select_task(obj["task"])
            if op == "initialize":
                result = self.registry.initialize(obj)
                backend = getattr(self.registry, "active_backend", lambda: None)()
                if backend is not None and fresh:   # same sampling key for the same observation tick in every method
                    jax = backend.jax
                    self.keys[obj["task"]] = jax.random.fold_in(jax.random.key(obj["seed"]), 2)
                return result
            if op == "request_log":      # diagnostics: requests as the server saw them
                since = obj.get("since", 0)
                return dict(total=len(self.request_log),
                            records=self.request_log[since:since + obj.get("limit", 2000)])
            if op == "datagram_log":     # since < 0: only the current length
                log, since = self.datagram_log, obj.get("since", -1)
                if since < 0:
                    return dict(total=log.total, base=log.base, records=[])
                return dict(total=log.total, base=log.base, records=log.since(since, obj.get("limit", 2000)))
            raise ValueError(f"Unknown control operation {op}")

        def done(fut):
            try:
                reply = dict(status="ok", **fut.result())
            except Exception as exc:
                reply = dict(status="error", error=f"{type(exc).__name__}: {exc}")
            self._send(stream_id, pack(CONTROL_REPLY, rid, 0, reply), end=True)

        loop.run_in_executor(self.executor, work).add_done_callback(
            lambda fut: loop.call_soon_threadsafe(done, fut))

    def _request(self, stream_id, rid, tick, obj, recv_ns):
        self.stream_of[rid] = stream_id
        self.rid_of_stream.setdefault(stream_id, rid)
        entry = dict(connection=id(self), mode=self.mode, epoch=obj.get("epoch"), request_id=rid, tick=tick,
                     recv_ns=recv_ns,
                     decision=None, infer_start_ns=None, infer_end_ns=None, reply_sent=None)
        self.request_log.append(entry)     # every request that reached the server (diagnostics)
        if obj.get("epoch") != getattr(self, "epoch", None):
            # A late request from an earlier episode (ticks restart every episode):
            # it must not reach the fresh book, where it would make new ticks look stale.
            entry["decision"] = "other_epoch"
            self._reset(stream_id, STALE_AT_SERVER)
            return
        book, epoch = self.book, getattr(self, "epoch", None)
        decision = book.arrived(tick)
        entry["decision"] = decision
        if decision == "stale":
            self._reset(stream_id, STALE_AT_SERVER)
            return
        if decision == "busy":
            self._send(stream_id, pack(BUSY, rid, tick), end=self.mode == "fis")
            return
        loop = asyncio.get_running_loop()
        prefix_tick = obj.get("base_tick")
        last = getattr(self, "last_chunk", None)
        if obj.get("server_prefix") and last is not None and prefix_tick is not None:
            # Server-held prefix: guide on the newest chunk this server produced (the one
            # the robot will most likely be executing when this reply arrives), shifted to
            # this request's observation tick, if it is newer than the robot's chunk.
            actions, last_tick = last
            horizon = len(obj["previous_actions"])
            offset = tick - last_tick
            if last_tick > prefix_tick and 0 < offset < horizon:
                zero = [0.0] * len(actions[0])
                obj = dict(obj, previous_actions=list(actions[offset:]) + [zero] * offset,
                           overlap_steps=horizon - offset,
                           predicted_steps=min(obj.get("predicted_steps_raw", obj["predicted_steps"]),
                                               horizon - offset))
                prefix_tick = last_tick

        def work():
            backend = getattr(self.registry, "active_backend", lambda: None)()
            key = self.keys.get(obj.get("task"))
            if backend is not None and key is not None:
                backend.rng = backend.jax.random.fold_in(key, tick)
            start = time.perf_counter()
            entry["infer_start_ns"] = WALL.now()
            result = self.registry.infer(obj)
            compute_ms = (time.perf_counter() - start) * 1000
            # K-pi0: pad inference to a pi0-scale compute time (docs/experiment_plan.md 1)
            if self.min_infer_ms and compute_ms < self.min_infer_ms:
                time.sleep((self.min_infer_ms - compute_ms) / 1000)
            return dict(result, compute_ms=compute_ms), (time.perf_counter() - start) * 1000

        def done(fut):
            # `book`: the episode's book at arrival (a new episode may have started since)
            entry["infer_end_ns"] = WALL.now()
            current_episode = epoch == getattr(self, "epoch", None)
            for other in list(book.sending):
                if _sender_finished(self._quic, self.stream_of.get(other, -1)):
                    book.reply_delivered(other)
            superseded = book.finished(rid, tick)
            if not obj.get("server_prefix"):
                # With a server-held prefix the newer chunk continues the older reply:
                # resetting that reply would leave the robot without the chunk it needs.
                for other in superseded:
                    self._reset(self.stream_of.get(other, -1), SUPERSEDED)
            if stream_id in self.dead or not current_episode:
                entry["reply_sent"] = False       # cancelled by the client, or an old episode
                book.reply_delivered(rid)
                return
            entry["reply_sent"] = True
            try:
                result, infer_ms = fut.result()
                reply = dict(actions=result["actions"], inference_ms=infer_ms, compute_ms=result.get("compute_ms"),
                             server_recv_ns=recv_ns,
                             server_reply_ns=WALL.now(), prefix_tick=prefix_tick,
                             predicted_steps=obj.get("predicted_steps"))
                self.last_chunk = (result["actions"], tick)
            except Exception as exc:
                reply = dict(error=f"{type(exc).__name__}: {exc}")
            self._send(stream_id, pack(REPLY, rid, tick, reply), end=self.mode == "fis")

        loop.run_in_executor(self.executor, work).add_done_callback(
            lambda fut: loop.call_soon_threadsafe(done, fut))


class _EmulatedTransport:
    """Outgoing half of the trace emulator: each datagram is delayed or dropped as the
    recorded downlink packet trace says for its send time."""

    def __init__(self, real, emulator):
        self.real, self.emulator = real, emulator

    def sendto(self, data, addr=None):
        self.emulator.schedule("down", lambda: self.real.sendto(data, addr), len(data))

    def __getattr__(self, name):
        return getattr(self.real, name)


class TraceEmulator:
    """Trace-driven link emulation at the server (Mahimahi-style, per datagram): the
    recorded one-way delay or loss of the probe sent closest after the same trace time,
    in each direction. Turns the loopback or a LAN into the recorded Wi-Fi link, so the
    live client and server can be exercised under weak conditions at a desk.

    link: an object with fate(direction, t_ms) -> delay ms or None (isr.trace_link.TraceLink,
    optionally wrapped by sim_run.make_link for added loss)."""

    def __init__(self, link, offset_ms=0.0, rate_kbps=None, max_queue_ms=200.0):
        self.link, self.offset_ms = link, offset_ms
        self.t0 = time.perf_counter()
        self.counts = defaultdict(int)
        # Optional bottleneck per direction (drop-tail queue): the recorded traces have
        # no bandwidth, so a sender faster than the path is otherwise never limited.
        self.rate_kbps, self.max_queue_ms = rate_kbps, max_queue_ms
        self.free_at = {"up": 0.0, "down": 0.0}

    def schedule(self, direction, deliver, size=0):
        now = time.perf_counter()
        t_ms = (now - self.t0) * 1000 + self.offset_ms
        self.counts[f"{direction}_sent"] += 1
        queue_s = 0.0
        if self.rate_kbps:
            start = max(now, self.free_at[direction])
            if (start - now) * 1000 > self.max_queue_ms:
                self.counts[f"{direction}_queue_dropped"] += 1
                return
            self.free_at[direction] = start + size * 8 / (self.rate_kbps * 1000)
            queue_s = self.free_at[direction] - now
        delay = self.link.fate(direction, t_ms)
        if delay is None:
            self.counts[f"{direction}_dropped"] += 1
            return
        asyncio.get_running_loop().call_later(queue_s + delay / 1000, deliver)

    def wrap(self, server):
        real_received = server.datagram_received
        server.datagram_received = lambda data, addr: self.schedule("up", lambda: real_received(data, addr),
                                                                    len(data))
        server._transport = _EmulatedTransport(server._transport, self)


class _LoggingTransport:
    def __init__(self, real, log):
        self.real, self.log = real, log

    def sendto(self, data, addr=None):
        self.log.note("tx", data, addr)
        if addr is None:
            self.real.sendto(data)
        else:
            self.real.sendto(data, addr)

    def __getattr__(self, name):
        return getattr(self.real, name)


class DatagramLog:
    """Every UDP datagram at one end: (wall ns, "tx"/"rx", size, 8-byte digest, peer).
    The same datagram has the same bytes at both ends, so matching digests of the
    client's and the server's logs gives each datagram's one-way delay or loss: a
    packet trace of the live traffic itself (write_packet_trace), with no probe load."""

    def __init__(self, cap=None):
        self.records, self.base, self.cap = [], 0, cap   # base: absolute index of records[0]

    @property
    def total(self):
        return self.base + len(self.records)

    def since(self, index, limit):
        start = max(0, index - self.base)
        return self.records[start:start + limit]

    def note(self, direction, data, addr=None):
        if self.cap is not None and len(self.records) >= self.cap:   # long-lived server: drop the oldest half
            half = len(self.records) // 2
            del self.records[:half]
            self.base += half
        self.records.append((WALL.now(), direction, len(data), hashlib.blake2b(data, digest_size=8).hexdigest(),
                             None if addr is None else f"{addr[0]}:{addr[1]}"))

    def wrap_receive(self, obj):
        """obj: an aioquic QuicServer or QuicConnectionProtocol. With a link emulator,
        call this before the emulator wraps obj (arrivals are logged after the emulated
        link) and wrap_send after it (sends are logged before the emulated link)."""
        real_received = obj.datagram_received

        def received(data, addr):
            self.note("rx", data, addr)
            real_received(data, addr)
        obj.datagram_received = received

    def wrap_send(self, obj):
        obj._transport = _LoggingTransport(obj._transport, self)

    def wrap_receiver(self, obj):
        self.wrap_receive(obj)
        self.wrap_send(obj)


def fetch_packet_trace(client, mode, since, out_dir, page=2000, tail_s=2.0, timeout=60.0, retries=3):
    """Fetch the server's datagram log from index `since` and write the matched trace.
    Both logs are cut where the fetch starts, so the bulk transfer of the log itself
    is not part of the trace. Small pages with retries for weak links; if the fetch
    fails or the server log was trimmed, the trace is written from what was fetched
    and marked truncated."""
    client_records = list(client.datagram_log.records)
    problems = []

    def call(obj):
        for attempt in range(retries):
            try:
                return client.control(mode, obj, timeout=timeout)
            except TimeoutError:
                if attempt == retries - 1:
                    raise

    server_records, index = [], since
    try:
        head = call(dict(operation="datagram_log", since=-1))
        end = head["total"]
        if index < head.get("base", 0):
            problems.append(f"server log trimmed: records {index}..{head['base']} lost")
            index = head["base"]
        while index < end:
            reply = call(dict(operation="datagram_log", since=index, limit=min(page, end - index)))
            if index < reply.get("base", 0):
                problems.append(f"server log trimmed during fetch at {index}")
                index = reply["base"]
                continue
            if not reply["records"]:
                break
            server_records.extend(tuple(r) for r in reply["records"])
            index += len(reply["records"])
    except BaseException as exc:
        problems.append(f"fetch stopped: {type(exc).__name__}: {exc}")
    if problems and server_records:
        # client datagrams after the last fetched server record would look lost
        # (clock offsets are covered by the tail trim)
        last = max(r[0] for r in server_records)
        client_records = [r for r in client_records if r[0] <= last]
    stats = write_packet_trace(client_records, server_records, out_dir, tail_s)
    if problems:
        stats["truncated"] = problems
    return stats


def write_packet_trace(client_records, server_records, out_dir, tail_s=2.0):
    """packets_up.csv / packets_down.csv in the packet-trace format (isr.trace_link
    loads them): flow 1 = client -> server, flow 2 = server -> client; one row per
    datagram sent, recv_ns empty if it never arrived. Server datagrams to other peers
    are excluded; the last tail_s seconds are dropped (arrivals may be unlogged)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    server_rx = {}
    for t, d, n, h, peer in server_records:
        if d == "rx":
            server_rx.setdefault(h, (t, peer))
    client_rx = {}
    for t, d, n, h, _ in client_records:
        if d == "rx":
            client_rx.setdefault(h, t)
    peers = {server_rx[h][1] for t, d, n, h, _ in client_records if d == "tx" and h in server_rx}
    # The client starts logging after each connection's handshake: per peer, server
    # datagrams sent before the first one the client logged would look lost.
    first_seen = {}
    for t, d, n, h, peer in server_records:
        if d == "tx" and peer in peers and h in client_rx:
            first_seen[peer] = min(first_seen.get(peer, t), t)
    stats = {}
    for name, flow, sent, arrivals in (
            ("up", "1", [(t, n, h) for t, d, n, h, _ in client_records if d == "tx"],
             {h: v[0] for h, v in server_rx.items()}),
            ("down", "2", [(t, n, h) for t, d, n, h, peer in server_records
                           if d == "tx" and peer in first_seen and t >= first_seen[peer]],
             client_rx)):
        if not sent:
            continue
        end = max(t for t, _, _ in sent) - tail_s * 1e9
        rows = [(t, n, arrivals.get(h)) for t, n, h in sorted(sent) if t <= end]
        with (out_dir / f"packets_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["flow", "seq", "fragment", "send_ns", "recv_ns", "excess_ms", "note", "bytes"])
            for i, (t, n, r) in enumerate(rows):
                w.writerow([flow, i, 0, t, "" if r is None else r, "", "", n])
        stats[name] = dict(datagrams=len(rows), lost_pct=100 * sum(r is None for _, _, r in rows) / max(1, len(rows)))
    return stats


def make_emulator(trace, random_loss=0.0, burst=None, offset_s=0.0, seed=1, burst_ms=None, rate_kbps=None):
    from wireless_rtc.isr.sim_run import make_link
    from wireless_rtc.isr.trace_link import TraceLink
    link = make_link(TraceLink(trace), dict(random_loss=random_loss, burst=burst, burst_ms=burst_ms), seed)
    return TraceEmulator(link, offset_s * 1000, rate_kbps=rate_kbps)


async def serve_rtc(host, port, registry, emulator=None):
    cert, key = self_signed("wireless-rtc-live")
    config = QuicConfiguration(is_client=False, alpn_protocols=list(ALPN.values()), idle_timeout=120.0)
    config.certificate, config.private_key = cert, key
    RtcServerProtocol.registry = registry
    server = await serve(host, port, configuration=config, create_protocol=RtcServerProtocol)
    log = RtcServerProtocol.datagram_log = DatagramLog(cap=2_000_000)
    log.wrap_receive(server)            # arrivals: logged after the emulated link
    if emulator is not None:
        emulator.wrap(server)
    log.wrap_send(server)               # sends: logged before the emulated link
    if emulator is not None:
        print(f"Emulating the recorded link {getattr(emulator.link, 'source', emulator.link)}", flush=True)
    print(f"Live RTC QUIC server on udp {host}:{port}; tasks {registry.available_tasks()}", flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        server.close()


class ActiveRegistry:
    """PolicyRegistry plus access to the active KinetixPolicy (for deterministic sampling keys)."""

    def __init__(self, checkpoint_dir):
        from wireless_rtc.server.policies import PolicyRegistry
        self.inner = PolicyRegistry(checkpoint_dir)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def active_backend(self):
        return self.inner._policies.get(self.inner._active)


# ============================================================================ client transport

class _ClientProtocol(QuicConnectionProtocol):
    def transmit(self):
        super().transmit()
        book = getattr(self, "book", None)
        if book is not None and getattr(self, "mode", None) == "fis":
            now_ms = time.perf_counter() * 1000
            backlogged = False
            for r in book.live():
                if r.stream_id is None:
                    continue
                times = self.upload_times.setdefault(r.request_id, [None, None])   # [all sent, all acked]
                if _upload_unsent(self._quic, r.stream_id):
                    backlogged = True
                elif times[0] is None:
                    times[0] = now_ms
            # acknowledgement: also for requests no longer live (the ACK of a request's last
            # packet usually arrives with its reply, after the reply took it out of live)
            for rid, times in self.upload_times.items():
                if times[1] is None and times[0] is not None:
                    sid = self.stream_of_rid.get(rid)
                    if sid is not None and _sender_finished(self._quic, sid):
                        times[1] = now_ms
            self.backlogged = backlogged

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.buffers = defaultdict(bytearray)
        self.book, self.events, self.mode = None, None, None
        self.stream_of_rid, self.rid_of_stream = {}, {}
        self.shared_stream = None
        self.control_waiters = {}
        self.adopt_view = ("newest", 0)          # set by run_episode (another thread; tuple swap)
        self.cancel_rule = "legacy"              # set per episode from the method spec (ClientBook.sent)
        self.backlogged = False                  # an upload still has unsent data (updated on transmit)
        self.upload_times = {}                   # request id -> [all data sent ms, all data acked ms]
        self.sent_base = {}
        self.newest_received = None
        self.terminated = threading.Event()

    def quic_event_received(self, event):
        now_ms = time.perf_counter() * 1000
        if isinstance(event, StreamDataReceived):
            buffer = self.buffers[event.stream_id]
            buffer.extend(event.data)
            for kind, rid, tick, _, obj in unpack_frames(buffer):
                if kind == CONTROL_REPLY:
                    waiter = self.control_waiters.pop(rid, None)
                    if waiter is not None and not waiter.done():
                        waiter.set_result(obj)
                elif kind in (REPLY, BUSY):
                    req = self.book.requests.get(rid)
                    if req is None or req.state != "live":
                        self.events.put(("late_after_cancel", rid, tick, None, now_ms))
                        continue
                    view = self.adopt_view          # (adopt rule, executing origin) from run_episode
                    has_actions = kind == REPLY and isinstance(obj, dict) and "actions" in obj
                    base = (obj or {}).get("prefix_tick", self.sent_base.get(rid))
                    # The control loop reads events once per tick, so the origin may lag:
                    # a reply chained on the newest reply already received is usable too.
                    usable = has_actions and (view[0] != "compatible" or base == view[1]
                                              or (base is not None and base == self.newest_received))
                    if has_actions:
                        self.newest_received = tick if self.newest_received is None else max(self.newest_received,
                                                                                              tick)
                    _, cancels = self.book.reply(rid, now_ms, busy=kind == BUSY, usable=usable)
                    self.events.put(("busy" if kind == BUSY else "reply", rid, tick, obj, now_ms))
                    self.apply(cancels)
            if event.end_stream:
                self.buffers.pop(event.stream_id, None)
        elif isinstance(event, StreamReset):
            rid = self.rid_of_stream.get(event.stream_id)
            if rid is not None:
                self.book.server_cancelled(rid, event.error_code)
                self.events.put(("server_reset", rid, None, REASONS.get(event.error_code), now_ms))
        elif isinstance(event, ConnectionTerminated):
            self.terminated.set()
            self.events.put(("connection_terminated", None, None, event.reason_phrase, now_ms))
            for waiter in self.control_waiters.values():
                if not waiter.done():
                    waiter.set_exception(ConnectionError(event.reason_phrase))

    def apply(self, cancels):
        for c in cancels:
            sid = self.stream_of_rid.get(c.request_id)
            if sid is None:
                continue
            for action in ((self._quic.reset_stream,) if c.reset_upload else ()) + \
                          ((self._quic.stop_stream,) if c.stop_reply else ()):
                try:
                    action(sid, c.code)
                except Exception:
                    pass
            self.events.put(("cancelled", c.request_id, None, REASONS[c.code], time.perf_counter() * 1000))
        if cancels:
            self.transmit()

    def probe_timeout_ms(self):
        loss = self._quic._loss
        if not loss._rtt_initialized:
            return None
        return (loss._rtt_smoothed + max(4 * loss._rtt_variance, 0.001) + loss.max_ack_delay) * 1000

    def send_request(self, rid, tick, payload):
        if self.mode == "fis":
            for r in self.book.live():
                if not r.upload_acked and r.stream_id is not None and _sender_finished(self._quic, r.stream_id):
                    self.book.upload_acknowledged(r.request_id)
            sid, end = self._quic.get_next_available_stream_id(), True
        else:
            if self.shared_stream is None:
                self.shared_stream = self._quic.get_next_available_stream_id()
            sid, end = self.shared_stream, False
        now_ms = time.perf_counter() * 1000
        # cancel_rule: "legacy" = cancel an older upload unacknowledged after a PTO (rule 3.2);
        #   "queued" = cancel an older upload part of which has not left the sender;
        #   "none" = no upload cancellation (expiry after H ticks still applies)
        rule = self.cancel_rule if self.mode == "fis" else "legacy"
        unsent = None if rule == "legacy" else [] if rule == "none" else [
            r.request_id for r in self.book.live() if r.stream_id is not None and _upload_unsent(self._quic, r.stream_id)]
        self.apply(self.book.sent(rid, tick, now_ms, stream_id=sid, upload_deadline_ms=self.probe_timeout_ms(),
                                  unsent=unsent))
        self.stream_of_rid[rid] = sid
        self.rid_of_stream.setdefault(sid, rid)
        self.sent_base[rid] = payload.get("base_tick") if isinstance(payload, dict) else None
        self._quic.send_stream_data(sid, pack(REQUEST, rid, tick, payload), end_stream=end)
        self.transmit()

    def send_control(self, rid, obj, waiter):
        sid = self._quic.get_next_available_stream_id()
        self.control_waiters[rid] = waiter
        self._quic.send_stream_data(sid, pack(CONTROL, rid, 0, obj), end_stream=True)
        self.transmit()


class QuicRtcClient:
    """One QUIC connection per method, driven from a background asyncio thread.

    The control loop calls send()/tick()/control() from its own thread; replies and
    transport events arrive on self.events (a thread-safe queue)."""

    def __init__(self, host, port, modes, horizon=8, connect_timeout=10.0):
        self.host, self.port, self.horizon = host, port, horizon
        self.events = {m: queue.Queue() for m in modes}
        self.protocols, self.books = {}, {}
        self.datagram_log = DatagramLog()
        self.ready = threading.Event()
        self.failure = None
        self._stop = None
        self._rid = 0
        self.contexts = {}
        self.reconnects = defaultdict(int)
        self.thread = threading.Thread(target=self._run, args=(modes,), name="quic-client", daemon=True)
        self.thread.start()
        if not self.ready.wait(connect_timeout) or self.failure:
            raise ConnectionError(f"QUIC connect to {host}:{port} failed: {self.failure or 'timeout'}")

    def _run(self, modes):
        async def main():
            self.loop = asyncio.get_running_loop()
            self._stop = asyncio.Event()
            try:
                for mode in modes:
                    await self._open(mode)
            except Exception as exc:
                self.failure = f"{type(exc).__name__}: {exc}"
                self.ready.set()
                return
            self.ready.set()
            await self._stop.wait()
            for ctx in self.contexts.values():
                try:
                    await ctx.__aexit__(None, None, None)
                except Exception:
                    pass
        run_precise(main())

    async def _open(self, mode):
        """(Re)open the connection of one method; runs on the QUIC thread."""
        old = self.contexts.pop(mode, None)
        if old is not None:
            try:
                await asyncio.wait_for(old.__aexit__(None, None, None), timeout=2)
            except Exception:
                pass
        config = QuicConfiguration(is_client=True, alpn_protocols=[ALPN[mode]],
                                   verify_mode=ssl.CERT_NONE, idle_timeout=120.0,
                                   server_name="wireless-rtc-live")
        ctx = connect(self.host, self.port, configuration=config, create_protocol=_ClientProtocol)
        proto = await asyncio.wait_for(ctx.__aenter__(), timeout=8)
        self.datagram_log.wrap_receiver(proto)   # handshake packets are not logged
        proto.mode, proto.book, proto.events = mode, ClientBook(BOOK_MODE[mode], horizon=self.horizon), \
            self.events[mode]
        self.protocols[mode], self.books[mode] = proto, proto.book
        self.contexts[mode] = ctx

    def reconnect(self, mode, give_up_s=900.0):
        """Open a new connection after the old one was terminated (e.g. an outage longer
        than the idle timeout). Blocks the control thread; only called between episodes."""
        deadline = time.perf_counter() + give_up_s
        while True:
            try:
                asyncio.run_coroutine_threadsafe(self._open(mode), self.loop).result(15)
                self.reconnects[mode] += 1
                print(f"reconnected ({mode})", flush=True)
                return
            except Exception as exc:
                if time.perf_counter() > deadline:
                    raise ConnectionError(f"could not reconnect ({mode}) for {give_up_s:.0f} s: {exc}")
                print(f"reconnect ({mode}) failed: {type(exc).__name__}; retrying", flush=True)
                time.sleep(2.0)

    def next_rid(self):
        self._rid += 1
        return self._rid

    def send(self, mode, rid, tick, payload):
        self.loop.call_soon_threadsafe(self.protocols[mode].send_request, rid, tick, payload)

    def tick(self, mode, current_tick):
        proto = self.protocols[mode]
        self.loop.call_soon_threadsafe(lambda: proto.apply(proto.book.tick(current_tick)))

    def control(self, mode, obj, timeout=60.0):
        if not self.connected(mode):
            self.reconnect(mode)
        proto, rid = self.protocols[mode], self.next_rid()

        async def call():
            waiter = asyncio.get_running_loop().create_future()
            proto.send_control(rid, obj, waiter)
            return await asyncio.wait_for(waiter, timeout)

        reply = asyncio.run_coroutine_threadsafe(call(), self.loop).result(timeout + 5)
        if reply.get("status") != "ok":
            raise RuntimeError(f"Server error for {obj.get('operation')}: {reply.get('error')}")
        return reply

    def reset_book(self, mode, timeout=5.0):
        """Start an episode: cancel whatever is still live and use a fresh ClientBook."""
        from wireless_rtc.isr.logic import Cancel, EXPIRED
        proto = self.protocols[mode]
        done = threading.Event()

        def work():
            live = proto.book.live()
            for r in live:
                r.state, r.reason = "cancelled", "episode_end"
            proto.apply([Cancel(r.request_id, EXPIRED, reset_upload=not r.upload_acked, stop_reply=True)
                         for r in live if proto.mode == "fis"])
            proto.book = ClientBook(BOOK_MODE[mode], horizon=self.horizon)
            proto.sent_base.clear()
            proto.newest_received = None
            self.books[mode] = proto.book
            if proto.mode in ("seq", "or"):
                # Close the episode's shared stream in both directions. Left open, every serial
                # episode leaked one stream; after 128 (aioquic's max_streams_bidi) the peer grants
                # no more, the next control stream never opens and initialize times out
                # (live dorm run, walker pair 28 = the 129th serial episode).
                sid = proto.shared_stream
                if sid is not None:
                    for close in (proto._quic.reset_stream, proto._quic.stop_stream):
                        try:
                            close(sid, EXPIRED)
                        except Exception:
                            pass
                    proto.transmit()
                proto.shared_stream = None
            done.set()

        self.loop.call_soon_threadsafe(work)
        if not done.wait(timeout):
            raise TimeoutError("reset_book timed out")

    def connected(self, mode):
        return not self.protocols[mode].terminated.is_set()

    def close(self):
        if self._stop is not None:
            self.loop.call_soon_threadsafe(self._stop.set)
        self.thread.join(timeout=10)


# ============================================================================ control loop

class AdaptiveWindow:
    """In-flight limit: start at w_init; every `interval` ticks +1 if no request was given
    up, halve on any give-up (outstanding for H ticks); within [w_min, w_max]."""

    def __init__(self, w_init=2, w_min=1, w_max=8, interval=10):
        self.window, self.w_min, self.w_max, self.interval = w_init, w_min, w_max, interval
        self.next_update, self.gave_up = interval, 0

    def give_up(self):
        self.gave_up += 1

    def update(self, tick):
        if tick < self.next_update:
            return
        self.window = max(self.w_min, self.window // 2) if self.gave_up else min(self.w_max, self.window + 1)
        self.gave_up, self.next_update = 0, tick + self.interval


WITHDRAWN = ("cancelled:superseded", "cancelled:stale_at_server", "server_reset:superseded",
             "server_reset:stale_at_server")


def _predict_steps(records, order, now_ms, window=8, q=0.5, initial_ms=60.0, control_ms=CONTROL_MS):
    """Censored rolling p50 (docs/isr_design.md 5.1): answered requests give their delay,
    unanswered ones their elapsed time as a lower bound; busy replies are skipped."""
    values = []
    for rid in reversed(order):
        r = records[rid]
        if r["outcome"] == "busy" or (r["reply_ms"] is None and r["outcome"] in WITHDRAWN):
            continue   # withdrawn by the method itself: no information about the network
        values.append((r["reply_ms"] if r["reply_ms"] is not None else now_ms) - r["sent_ms"])
        if len(values) == window:
            break
    if not values:
        return delay_steps(initial_ms, control_ms)
    values.sort()
    return delay_steps(values[min(len(values) - 1, int(q * len(values)))], control_ms)


def _predict_inference_steps(records, order, window=8, initial_ms=12.0, control_ms=CONTROL_MS):
    """Vanilla RTC: rolling p50 of the server's inference time only (network delay ignored)."""
    values = [records[rid]["inference_ms"] for rid in reversed(order)
              if records[rid].get("inference_ms") is not None][:window]
    if not values:
        return delay_steps(initial_ms, control_ms)
    values.sort()
    return delay_steps(values[len(values) // 2], control_ms)


def run_episode(client, method, spec, step, observation, state, initial_actions, max_steps, task,
                action_ranges=None, telemetry=None, sleep=True, epoch=None):
    """Paced live episode (20 ms ticks). Returns (result dict, request records)."""
    mode = spec["mode"]
    horizon, action_dim = len(initial_actions), len(initial_actions[0])
    zero = [0.] * action_dim
    s_min = spec.get("s_min", 1)
    window_spec = spec.get("window", 1)
    adaptive = AdaptiveWindow(**spec.get("adaptive", {})) if window_spec == "adaptive" else None
    adopt = spec.get("adopt", "newest")
    control_ms = float(spec.get("control_ms") or CONTROL_MS)   # K-pi0: 125 ms per tick
    pad_bytes = int(spec.get("pad_bytes") or 0)
    if spec.get("predictor") == "inference":      # vanilla RTC
        predict = lambda now_ms: _predict_inference_steps(records, order, control_ms=control_ms)
    else:                                          # wireless RTC: full response time
        predict = lambda now_ms: _predict_steps(records, order, now_ms, control_ms=control_ms)
    backup = None                        # (actions, observation tick, request id)
    client.reset_book(mode)
    proto = client.protocols[mode]
    proto.adopt_view = (adopt, 0)
    proto.cancel_rule = spec.get("cancel_rule", "legacy")
    backpressure = bool(spec.get("backpressure"))
    events = client.events[mode]
    while not events.empty():            # leftovers of the previous episode
        events.get_nowait()
    chunk, origin = initial_actions, 0
    records, order, outstanding = {}, [], set()
    counts = defaultdict(int)
    jumps, age_hist = [], [0] * (horizon + 1)
    previous_action, previous_empty, previous_origin = None, True, None
    last_sent, solved, tick = -10**9, False, 0
    wifi_rows = []
    boundary = time.perf_counter()     # start of the current tick
    while tick < max_steps:
        now_ms = time.perf_counter() * 1000
        # 1. replies and transport events received so far
        while True:
            try:
                kind, rid, rtick, obj, at_ms = events.get_nowait()
            except queue.Empty:
                break
            r = records.get(rid)
            if r is None:
                counts[f"event_{kind}"] += 1
                continue
            if kind in ("reply", "busy") and r["reply_ms"] is None:
                r["reply_ms"] = at_ms
            if kind == "busy":
                r["outcome"] = "busy"
                outstanding.discard(rid)
            elif kind == "reply":
                outstanding.discard(rid)
                if obj is None or "actions" not in obj:
                    r["outcome"] = "server_error"
                    continue
                r.update(inference_ms=obj.get("inference_ms"), server_recv_ns=obj.get("server_recv_ns"),
                         server_reply_ns=obj.get("server_reply_ns"))
                if obj.get("prefix_tick") is not None:      # the server chose the guidance prefix
                    r.update(base=obj["prefix_tick"], d=obj.get("predicted_steps", r["d"]))
                age = tick - r["tick"]
                if r["outcome"] == "given_up":
                    pass                                   # keep the give-up as its outcome
                elif r["tick"] <= origin:
                    r["outcome"] = "older_than_executing"
                elif age >= horizon:
                    r["outcome"] = "expired_on_arrival"
                elif adopt == "compatible" and r["base"] != origin:
                    # Its guidance prefix continues a chunk that is no longer executing:
                    # switching now would jump. Keep the newest such reply as a backup.
                    r["outcome"] = "backup"
                    if backup is None or r["tick"] > backup[1]:
                        backup = (obj["actions"], r["tick"], rid)
                else:
                    r["outcome"] = "adopted"
                    r["adopted_tick"] = tick
                    counts["stale_prefix"] += r["base"] != origin
                    counts["mismatched_switches"] += age > r["d"]
                    chunk, origin = obj["actions"], r["tick"]
                    counts["switches"] += 1
                    if backup is not None and backup[1] <= origin:
                        backup = None
            elif kind in ("cancelled", "server_reset"):
                r.setdefault("cancel_ms", at_ms)
                outstanding.discard(rid)
                if kind == "cancelled" and obj in CONGESTION and adaptive is not None                         and proto.cancel_rule != "legacy":   # legacy variants keep their old behaviour
                    adaptive.give_up()          # the path is slower than our send rate: shrink W
                if r["outcome"] == "pending":
                    r["outcome"] = f"{kind}:{obj}"
        # 1b. executing chunk exhausted: fall back to the newest unexpired backup
        if backup is not None and tick - backup[1] >= horizon:
            backup = None
        need = horizon
        if backup is not None and spec.get("early_backup"):
            need = horizon - 1 - predict(now_ms)
        if backup is not None and tick - origin >= need and backup[1] > origin:
            chunk, origin = backup[0], backup[1]
            records[backup[2]].update(outcome="backup_adopted", adopted_tick=tick)
            counts["backup_switches"] += 1
            counts["switches"] += 1
            backup = None
        proto.adopt_view = (adopt, origin)     # lets the transport supersede only on usable replies
        # 2. give up on requests that can no longer be executed (the serial client waits
        # longer, like the simulator: it sends nothing new while its request is live)
        give_up_after = 4 * horizon if mode == "seq" else horizon
        for rid in [x for x in outstanding if tick - records[x]["tick"] >= give_up_after]:
            outstanding.discard(rid)
            if records[rid]["outcome"] == "pending":
                records[rid]["outcome"] = "given_up"
            counts["given_up"] += 1
            if adaptive is not None:
                adaptive.give_up()
        if mode == "fis":
            client.tick(mode, tick)
        if adaptive is not None:
            adaptive.update(tick)
        limit = adaptive.window if adaptive is not None else (1 if mode == "seq" else int(window_spec))
        counts["window_sum"] += limit
        # 3. send the newest observation if the schedule allows it
        offset = tick - origin
        runway = max(0, horizon - offset)
        held = backpressure and proto.backlogged and len(outstanding) < limit and tick >= last_sent + s_min
        counts["held"] += held
        if not held and len(outstanding) < limit and tick >= last_sent + s_min and client.connected(mode):
            raw_d = predict(now_ms)
            d = min(raw_d, runway)
            previous = list(chunk[offset:]) + [zero] * (horizon - runway) if runway else [zero] * horizon
            rid = client.next_rid()
            payload = dict(task=task, observation=observation, previous_actions=previous, predicted_steps=d,
                           overlap_steps=runway, observation_tick=tick, method="wireless_rtc",
                           base_tick=origin, server_prefix=bool(spec.get("server_prefix")),
                           predicted_steps_raw=raw_d, epoch=epoch)
            if pad_bytes:            # K-pi0: image-sized uploads
                payload["pad"] = "x" * pad_bytes
            records[rid] = dict(request_id=rid, tick=tick, sent_ms=now_ms, base=origin, d=d, reply_ms=None,
                                outcome="pending", adopted_tick=None, inference_ms=None,
                                server_recv_ns=None, server_reply_ns=None, wall_ns=WALL.now(),
                                window=limit)
            order.append(rid)
            outstanding.add(rid)
            client.send(mode, rid, tick, payload)
            last_sent = tick
            counts["requests"] += 1
        # 4. execute one action
        empty = not 0 <= offset < horizon
        action = zero if empty else list(chunk[offset])
        age_hist[horizon if empty else offset] += 1
        if previous_action is not None and not previous_empty and not empty and previous_origin != origin \
                and action_ranges is not None:
            parts = [(a - b) / s for a, b, s in zip(action, previous_action, action_ranges) if s > 0]
            if parts:
                jumps.append(math.sqrt(sum(x * x for x in parts)))
        observation, state, success, done = step(state, action)
        solved = solved or success
        previous_action, previous_empty, previous_origin = action, empty, origin
        overran = (time.perf_counter() - boundary) * 1000 > control_ms
        counts["overrun_ticks"] += overran
        tick += 1
        if done:
            break
        if overran:
            # Never run a burst of catch-up ticks after an overrun (that would compress
            # physics time and shrink network delay in tick units): start the next tick now.
            boundary = time.perf_counter()
        else:
            boundary += control_ms / 1000
            if sleep:
                while (wait := boundary - time.perf_counter()) > 0:
                    time.sleep(wait)
    for rid, r in records.items():         # upload timing seen by the transport (fis)
        times = proto.upload_times.get(rid)
        if times:
            r.update(upload_sent_ms=times[0], upload_acked_ms=times[1])
    executed = sum(age_hist[:-1])
    longest = streak = 0
    result = dict(method=method, success=bool(solved), steps=tick, stall_ticks=age_hist[horizon], control_ms=control_ms,
                  connection_lost=not client.connected(mode),
                  age_hist=json.dumps(age_hist),
                  exec_age_mean_ticks=(sum(i * n for i, n in enumerate(age_hist[:-1])) / executed) if executed else None,
                  jump_p95=sorted(jumps)[int(0.95 * (len(jumps) - 1))] if jumps else None,
                  mean_window=counts["window_sum"] / max(1, tick),
                  busy=sum(r["outcome"] == "busy" for r in records.values()),
                  adopted=sum(r["outcome"] == "adopted" for r in records.values()),
                  **{k: v for k, v in counts.items() if k != "window_sum"})
    return result, list(records.values())


REQUEST_FIELDS = ["task", "episode", "method", "request_id", "tick", "wall_ns", "sent_ms", "reply_ms", "latency_ms",
                  "outcome", "adopted_tick", "base", "d", "window", "inference_ms", "server_recv_ns", "server_reply_ns",
                  "upload_sent_ms", "upload_acked_ms", "cancel_ms"]


def run_session(server, port, config, output, telemetry_interface=None, wifi=True, notes=""):
    """Interleaved live comparison: for each task, each episode seed runs every method
    back to back (method order alternates between episodes)."""
    from wireless_rtc.network.wifi import WifiSampler
    from wireless_rtc.simulation.kinetix import KinetixSimulator
    from wireless_rtc.tasks import TASKS
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    methods = config["methods"]
    manifest = dict(kind="live_rtc_quic", label=LABEL, config=config, server=server, port=port, notes=notes,
                    status="running", started_wall_ns=WALL.now())
    save = lambda: (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save()
    modes = sorted({spec["mode"] for spec in methods.values()})
    client = QuicRtcClient(server, port, modes)
    sampler = WifiSampler(output / "wifi.csv", telemetry_interface, 1000) if wifi else None
    episodes_rows = []
    log_start = request_log_start = None
    try:
        with (sampler if sampler is not None else nullcontext()), \
                (output / "requests.csv").open("w", newline="", encoding="utf-8") as rf:
            rw = csv.DictWriter(rf, fieldnames=REQUEST_FIELDS, extrasaction="ignore")
            rw.writeheader()
            manifest["server_describe"] = client.control(modes[0], dict(operation="describe"))
            want = float(config.get("min_infer_ms", 0.0))
            have = float(manifest["server_describe"].get("min_infer_ms", 0.0))
            if abs(want - have) > 1e-6:
                raise RuntimeError(f"config needs a server started with --min-infer-ms {want:g}; "
                                   f"this server pads inference to {have:g} ms")
            log_start = client.control(modes[0], dict(operation="datagram_log", since=-1))["total"]
            request_log_start = client.control(modes[0], dict(operation="request_log", since=10**12))["total"]
            save()
            for task in config["tasks"]:
                sim = KinetixSimulator(TASKS[task], config["seed"])
                jax, jnp, np = sim.jax, sim.jnp, sim.np
                space = sim.env.action_space(sim.params)
                action_ranges = np.asarray(space.high - space.low).tolist()
                for mode in modes:
                    selected = client.control(mode, dict(operation="select_task", task=task))
                    if selected.get("level_sha256") != sim.level_sha256:
                        raise RuntimeError(f"Server level for {task} does not match the client")
                names = list(methods)
                for episode in range(config.get("first_episode", 0), config["episodes_per_task"]):
                    seed = (config["seed"] + episode) % 2**32
                    order = names if episode % 2 == 0 else names[::-1]
                    for method in order:
                        spec = methods[method]
                        key = jax.random.key(seed)
                        obs, state = sim.reset(key)
                        jax.block_until_ready(sim.step(key, state, jnp.zeros(sim.action_dim)))
                        client.reset_book(spec["mode"])  # cancel leftovers before the server resets
                        for attempt in range(5):     # an outage can stall a control exchange
                            # a new, larger epoch per attempt: a delayed earlier attempt is ignored
                            epoch = client.next_rid()
                            request = dict(operation="initialize", task=task,
                                           observation=np.asarray(obs).tolist(), seed=seed, epoch=epoch)
                            try:
                                initial = client.control(spec["mode"], request, timeout=20.0)
                                break
                            except (TimeoutError, ConnectionError) as exc:
                                manifest["control_timeouts"] = manifest.get("control_timeouts", 0) + 1
                                print(f"initialize failed ({task} ep {episode} {method}: {type(exc).__name__}), "
                                      "retrying", flush=True)
                                # a connection can stay open yet stop answering: reconnect anyway
                                client.reconnect(spec["mode"])
                                client.reset_book(spec["mode"])
                        else:
                            raise TimeoutError("initialize failed 5 times: is the server reachable?")
                        manifest["reconnects"] = dict(client.reconnects)
                        env_key = jax.random.fold_in(key, 1)

                        def step(state, action):
                            nonlocal env_key
                            env_key, step_key = jax.random.split(env_key)
                            o, s, reward, done, info = sim.step(step_key, state, jnp.asarray(action))
                            return np.asarray(o).tolist(), s, bool(info.get("success", reward > 0)), bool(done)

                        spec = dict(spec, control_ms=config.get("control_ms", CONTROL_MS),
                                    pad_bytes=config.get("pad_bytes", 0))
                        result, records = run_episode(client, method, spec, step, np.asarray(obs).tolist(), state,
                                                      initial["actions"], int(sim.params.max_timesteps), task,
                                                      action_ranges=action_ranges, epoch=epoch)
                        for r in records:
                            rw.writerow(dict(r, task=task, episode=episode, method=method,
                                             latency_ms=None if r["reply_ms"] is None else r["reply_ms"] - r["sent_ms"]))
                        rf.flush()
                        result.update(task=task, episode=episode, seed=seed, wall_ns=WALL.now())
                        episodes_rows.append(result)
                        _write(output / "episodes.csv", episodes_rows)
                        print(f"{task} ep {episode} {method}: success={result['success']} stall={result['stall_ticks']} "
                              f"requests={result['requests']} adopted={result['adopted']} busy={result['busy']}",
                              flush=True)
                        time.sleep(0.5)    # let the previous method's last replies drain
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                        error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["summary"] = summarize(episodes_rows)
        save()                # before the trace fetch, which a second Ctrl+C may abort
        if log_start is not None and client.connected(modes[0]):
            try:      # packet trace of the session's own traffic (isr.trace_link format)
                manifest["packet_trace"] = fetch_packet_trace(client, modes[0], log_start, output / "packet_trace")
            except BaseException as exc:
                manifest["packet_trace"] = dict(error=f"{type(exc).__name__}: {exc}")
        if request_log_start is not None and client.connected(modes[0]):
            try:      # diagnostics: every request as the server saw it
                rows, index = [], request_log_start
                while True:
                    page = client.control(modes[0], dict(operation="request_log", since=index), timeout=60)
                    rows.extend(page["records"])
                    index += len(page["records"])
                    if not page["records"] or index >= page["total"]:
                        break
                _write(output / "server_requests.csv", rows)
                manifest["server_requests"] = len(rows)
            except Exception as exc:
                manifest["server_requests"] = f"{type(exc).__name__}: {exc}"
        client.close()
        manifest["ended_wall_ns"] = WALL.now()
        manifest["summary"] = summarize(episodes_rows)
        save()
        print(json.dumps(manifest["summary"], indent=2), flush=True)
    return output


def _write(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _mean(values):
    values = [float(v) for v in values if v not in (None, "")]
    return sum(values) / len(values) if values else None


def summarize(rows):
    """Per method: success, stall %, mean observation age; per task and pooled; paired
    (same task and seed) success comparison of every method against the first one."""
    out = {}
    methods = list(dict.fromkeys(r["method"] for r in rows))
    # Only seeds that every method completed on a live connection: an aborted or
    # disconnected episode would otherwise count for one method only.
    n_all = len(rows)
    valid = [r for r in rows if not r.get("connection_lost")]
    have = defaultdict(set)
    for r in valid:
        have[(r["task"], r["seed"])].add(r["method"])
    rows = [r for r in valid if have[(r["task"], r["seed"])] >= set(methods)]
    out["excluded_episodes"] = n_all - len(rows)
    for m in methods:
        items = [r for r in rows if r["method"] == m]
        ticks = sum(r["steps"] for r in items)
        out[m] = dict(episodes=len(items), success_pct=100 * sum(r["success"] for r in items) / max(1, len(items)),
                      stall_pct=100 * sum(r["stall_ticks"] for r in items) / max(1, ticks),
                      requests_per_s=sum(r.get("requests", 0) for r in items)
                      / max(1e-9, sum(r["steps"] * float(r.get("control_ms") or CONTROL_MS) for r in items) / 1000),
                      # control-loop overruns stretch episode time and hide latency in tick units:
                      # compare across methods, and distrust a session where they differ
                      overrun_pct=100 * sum(r.get("overrun_ticks", 0) for r in items) / max(1, ticks),
                      stale_prefix_pct=100 * sum(r.get("stale_prefix", 0) for r in items)
                      / max(1, sum(r.get("switches", 0) for r in items)),
                      jump_p95_mean=_mean([r.get("jump_p95") for r in items]))
    if methods:
        base = {(r["task"], r["seed"]): r["success"] for r in rows if r["method"] == methods[0]}
        for m in methods[1:]:
            only_m = only_base = 0
            for r in rows:
                if r["method"] == m and (r["task"], r["seed"]) in base:
                    only_m += r["success"] and not base[(r["task"], r["seed"])]
                    only_base += base[(r["task"], r["seed"])] and not r["success"]
            n = only_m + only_base
            p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_m, only_base) + 1)) / 2**n) if n else 1.0
            out[m][f"paired_vs_{methods[0]}"] = dict(only_this=only_m, only_baseline=only_base, mcnemar_p=p)
    return out


# ============================================================================ CLI

def main(argv=None):
    from wireless_rtc.run_paths import add_output_arguments, resolve_output
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="QUIC policy server")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=4434)
    s.add_argument("--checkpoint-dir", default="checkpoints/24/policies")
    s.add_argument("--min-infer-ms", type=float, default=0.0,
                   help="Pad every inference to at least this long (K-pi0 configuration: 90)")
    s.add_argument("--emulate-trace", help="Desk testing only: a packet-trace phase_a folder; every datagram "
                   "is delayed or dropped as recorded (results are EMULATED, not live Wi-Fi)")
    s.add_argument("--emulate-loss", type=float, default=0.0, help="Extra random datagram loss on top of the trace")
    s.add_argument("--emulate-burst", type=float, help="Mean burst length in datagrams (traffic-dependent; "
                   "prefer --emulate-burst-ms)")
    s.add_argument("--emulate-burst-ms", type=float, help="Mean outage length in ms of the extra loss (time-based)")
    s.add_argument("--emulate-offset-s", type=float, default=0.0, help="Start this far into the trace")
    s.add_argument("--emulate-rate-kbps", type=float, help="Bottleneck rate per direction (drop-tail, 200 ms queue)")
    r = sub.add_parser("run", help="Interleaved live comparison over QUIC")
    r.add_argument("--server", required=True)
    r.add_argument("--port", type=int, default=4434)
    r.add_argument("--config", default="configs/live_rtc.json")
    r.add_argument("--episodes-per-task", type=int)
    r.add_argument("--tasks", nargs="+")
    r.add_argument("--first-episode", type=int, default=0)
    r.add_argument("--no-wifi", action="store_true")
    r.add_argument("--wifi-interface")
    r.add_argument("--notes", default="")
    add_output_arguments(r)
    r.set_defaults(experiment="final", split="test")
    args = parser.parse_args(argv)
    if args.cmd == "serve":
        from wireless_rtc.network.packet_trace import high_resolution_timers
        high_resolution_timers()
        emulator = (make_emulator(args.emulate_trace, args.emulate_loss, args.emulate_burst, args.emulate_offset_s,
                                  burst_ms=args.emulate_burst_ms, rate_kbps=args.emulate_rate_kbps)
                    if args.emulate_trace else None)
        RtcServerProtocol.min_infer_ms = args.min_infer_ms
        run_precise(serve_rtc(args.host, args.port, ActiveRegistry(args.checkpoint_dir), emulator))
        return
    from wireless_rtc.network.packet_trace import high_resolution_timers
    high_resolution_timers()
    args.command = "live-rtc"
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.episodes_per_task:
        config["episodes_per_task"] = args.episodes_per_task
    if args.tasks:
        config["tasks"] = args.tasks
    if args.first_episode:
        config["first_episode"] = args.first_episode     # resume an interrupted session
    output = resolve_output(args)
    print(f"Output: {output}", flush=True)
    run_session(args.server, args.port, config, output, telemetry_interface=args.wifi_interface,
                wifi=not args.no_wifi, notes=args.notes)


if __name__ == "__main__":
    main()
