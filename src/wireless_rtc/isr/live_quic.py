"""Live QUIC probe: OR (one shared stream) and FIS (stream per request, freshness-first
cancellation) over the real network, against a server with one inference slot.

There is no policy here. The server holds each accepted request for a fixed
service time (default 10 ms, the measured CPU inference time on the Dallas server)
and replies with a chunk-sized payload. Requests carry a 5.6 KB observation-sized
payload every 40 ms. The point is to record what the transport does on the real
link, so that the simulator can be checked against it.

Server:  ProbeServer.serve(...)  (one ServerBook per connection; the mode is the ALPN)
Client:  run_probe(...)          (one connection per mode, run concurrently)
"""
import asyncio
from collections import defaultdict
import csv
import os
from pathlib import Path
import ssl
import struct
import time

from aioquic.asyncio import QuicConnectionProtocol, connect, serve
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.events import (ConnectionTerminated, ProtocolNegotiated, StopSendingReceived,
                                 StreamDataReceived, StreamReset)

from wireless_rtc.isr.logic import ClientBook, ServerBook, STALE_AT_SERVER, SUPERSEDED, REASONS

ALPN = {"or": "wrtc-or", "is": "wrtc-is", "fis": "wrtc-fis"}
MODE_OF_ALPN = {v: k for k, v in ALPN.items()}
BODY = struct.Struct("!IIIBQ")          # session, request_id, tick, kind, send_ns
KIND_REQUEST, KIND_REPLY, KIND_BUSY = 1, 2, 3
REQUEST_BYTES, REPLY_BYTES, BUSY_BYTES = 5664, 1230, 64
CONTROL_MS = 20.0


def run_precise(coro):
    """Run a coroutine on an event loop whose clock is perf_counter.

    On Windows with Python < 3.13, loop.time() (time.monotonic) ticks in 15.6 ms
    steps and asyncio treats anything due within that resolution as ready now, so
    call_later(0.010) fires immediately and aioquic's loss/ACK timers are coarse.
    """
    import sys
    from wireless_rtc.network.packet_trace import high_resolution_timers
    high_resolution_timers()
    base = asyncio.ProactorEventLoop if sys.platform == "win32" else asyncio.SelectorEventLoop

    class PreciseLoop(base):
        def time(self):
            return time.perf_counter()

    loop = PreciseLoop()
    loop._clock_resolution = 1e-6
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            asyncio.set_event_loop(None)
            loop.close()


def frame(session, request_id, tick, kind, size):
    body = BODY.pack(session, request_id, tick, kind, time.time_ns())
    body += os.urandom(max(0, size - 4 - len(body)))
    return struct.pack("!I", len(body)) + body


def take_frames(buffer):
    """Pop complete frames from a bytearray; returns list of BODY tuples."""
    out = []
    while len(buffer) >= 4:
        length = struct.unpack_from("!I", buffer)[0]
        if len(buffer) < 4 + length:
            break
        out.append(BODY.unpack_from(buffer, 4))
        del buffer[:4 + length]
    return out


def _upload_unsent(quic, stream_id):
    """True while part of what we wrote on the stream has never been transmitted
    (still waiting in aioquic's send buffer). aioquic internals (pinned 1.9.2)."""
    stream = quic._streams.get(stream_id)
    return stream is not None and stream.sender.highest_offset < stream.sender._buffer_stop


def _sender_finished(quic, stream_id):
    """True once everything we sent on the stream (with FIN) is acknowledged.
    Uses aioquic internals (pinned 1.9.2); a discarded stream counts as finished."""
    stream = quic._streams.get(stream_id)
    return stream is None or stream.sender.is_finished


def self_signed(common_name="wireless-rtc-probe"):
    import datetime
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=30)).sign(key, hashes.SHA256()))
    return cert, key


class StreamingQlog:
    """qlog writer that streams each event to a gzip JSON-SEQ file (.sqlog.gz).

    aioquic's QuicFileLogger keeps every event in memory until the connection
    closes; over minutes that heap growth caused garbage-collection pauses of up to
    300 ms that stalled the probe. This writes events as they happen instead.
    """

    def __init__(self, directory):
        from aioquic.quic.logger import QuicLoggerTrace
        import gzip
        import json as _json
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        outer = self

        class Trace(QuicLoggerTrace):
            def __init__(self, *, is_client, odcid):
                super().__init__(is_client=is_client, odcid=odcid)
                self.file = gzip.open(outer.directory / f"{odcid.hex()}.sqlog.gz", "wt", encoding="utf-8")
                header = self.to_dict()
                header.pop("events")
                self.file.write("\x1e" + _json.dumps({"qlog_format": "JSON-SEQ", "qlog_version": "0.3",
                                                      "trace": header}) + "\n")

            def log_event(self, *, name, data):
                self.file.write("\x1e" + _json.dumps({"time": self.encode_time(time.time()),
                                                      "name": name, "data": data}) + "\n")

        self.Trace = Trace

    def start_trace(self, is_client, odcid):
        return self.Trace(is_client=is_client, odcid=odcid)

    def end_trace(self, trace):
        trace.file.close()


class EventLog:
    FIELDS = ("wall_ns", "session", "mode", "connection", "request_id", "tick", "event", "detail")

    def __init__(self, path):
        self.file = open(path, "a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if self.file.tell() == 0:
            self.writer.writerow(self.FIELDS)

    def write(self, *row):
        self.writer.writerow((time.time_ns(),) + row)

    def flush(self):
        self.file.flush()

    def close(self):
        self.file.close()


# --------------------------------------------------------------------------- server

class ServerProtocol(QuicConnectionProtocol):
    service_ms = 10.0
    log_root = Path(".")
    _logs = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = None
        self.book = None
        self.buffers = defaultdict(bytearray)
        self.stream_of = {}
        self.dead_streams = set()
        self.session = None
        self.conn = os.urandom(3).hex()

    def _log(self, *row):
        if self.session is None:
            return
        log = ServerProtocol._logs.get(self.session)
        if log is None:
            log = ServerProtocol._logs[self.session] = EventLog(self.log_root / f"quic_{self.session:08x}.csv")
        log.write(self.session, self.mode, self.conn, *row)

    def quic_event_received(self, event):
        if isinstance(event, ProtocolNegotiated):
            self.mode = MODE_OF_ALPN.get(event.alpn_protocol, "or")
            self.book = ServerBook(self.mode)
        elif isinstance(event, StreamDataReceived):
            buffer = self.buffers[event.stream_id]
            buffer.extend(event.data)
            for session, rid, tick, kind, send_ns in take_frames(buffer):
                if kind == KIND_REQUEST:
                    self.session = session
                    self._request(event.stream_id, rid, tick)
            if event.end_stream:
                self.buffers.pop(event.stream_id, None)
        elif isinstance(event, StreamReset):
            self.dead_streams.add(event.stream_id)
            self.buffers.pop(event.stream_id, None)
            self._log(self._rid(event.stream_id), "", "client_reset", REASONS.get(event.error_code, event.error_code))
        elif isinstance(event, StopSendingReceived):
            self.dead_streams.add(event.stream_id)
            rid = self._rid(event.stream_id)
            if self.book is not None and rid != "":
                self.book.reply_delivered(rid)
            if self.mode != "or":
                self._reset(event.stream_id, event.error_code)
            self._log(rid, "", "client_stop", REASONS.get(event.error_code, event.error_code))
        elif isinstance(event, ConnectionTerminated):
            self._log("", "", "connection_terminated", event.reason_phrase)
            log = ServerProtocol._logs.get(self.session)
            if log:
                log.flush()

    def _rid(self, stream_id):
        for rid, sid in self.stream_of.items():
            if sid == stream_id:
                return rid
        return ""

    def _reset(self, stream_id, code):
        try:
            self._quic.reset_stream(stream_id, code)
        except Exception:  # stream already finished or closed
            pass

    def _request(self, stream_id, rid, tick):
        self.stream_of[rid] = stream_id
        if self.book is None:
            self.mode, self.book = "or", ServerBook("or")
        decision = self.book.arrived(tick)
        self._log(rid, tick, "arrived", decision)
        if decision == "stale":
            self._reset(stream_id, STALE_AT_SERVER)
            self.transmit()
        elif decision == "busy":
            self._send(stream_id, frame(self.session, rid, tick, KIND_BUSY, BUSY_BYTES))
        else:
            asyncio.get_running_loop().call_later(self.service_ms / 1000, self._finish, stream_id, rid, tick)

    def _finish(self, stream_id, rid, tick):
        for other in list(self.book.sending):
            if _sender_finished(self._quic, self.stream_of.get(other, -1)):
                self.book.reply_delivered(other)
        superseded = self.book.finished(rid, tick)
        for other in superseded:
            self._reset(self.stream_of[other], SUPERSEDED)
            self._log(other, "", "reply_reset", "superseded")
        if stream_id in self.dead_streams:
            self.book.reply_delivered(rid)
            self._log(rid, tick, "reply_skipped", "stream cancelled by client")
            self.transmit()
            return
        self._send(stream_id, frame(self.session, rid, tick, KIND_REPLY, REPLY_BYTES))
        self._log(rid, tick, "reply_sent", "")

    def _send(self, stream_id, data):
        try:
            self._quic.send_stream_data(stream_id, data, end_stream=self.mode != "or")
        except Exception as exc:
            self._log(self._rid(stream_id), "", "send_failed", type(exc).__name__)
        self.transmit()


async def serve_probe(host, port, log_root, service_ms=10.0):
    log_root = Path(log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    cert, key = self_signed()
    config = QuicConfiguration(is_client=False, alpn_protocols=list(ALPN.values()), idle_timeout=60.0)
    config.certificate, config.private_key = cert, key
    ServerProtocol.service_ms, ServerProtocol.log_root = service_ms, log_root
    server = await serve(host, port, configuration=config, create_protocol=ServerProtocol)
    print(f"QUIC probe server on udp {host}:{port}, service {service_ms} ms, logs {log_root}", flush=True)
    try:
        while True:
            await asyncio.sleep(5)
            for log in ServerProtocol._logs.values():
                log.flush()
    finally:
        server.close()


# --------------------------------------------------------------------------- client

class ClientProtocol(QuicConnectionProtocol):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.book = None
        self.buffers = defaultdict(bytearray)
        self.rid_of_stream = {}
        self.stream_of_rid = {}
        self.shared_stream = None
        self.on_event = None
        self.terminated = asyncio.Event()

    def setup(self, book, on_event):
        self.book, self.on_event = book, on_event

    def quic_event_received(self, event):
        if self.book is None:
            return
        now = time.perf_counter() * 1000
        if isinstance(event, StreamDataReceived):
            buffer = self.buffers[event.stream_id]
            buffer.extend(event.data)
            for session, rid, tick, kind, send_ns in take_frames(buffer):
                busy = kind == KIND_BUSY
                req = self.book.requests.get(rid)
                if req is not None and req.state != "live":
                    self.on_event(rid, "reply_after_cancel", req.state)
                    continue
                adopted, cancels = self.book.reply(rid, now, busy=busy)
                self.on_event(rid, "reply_busy" if busy else ("reply_adopted" if adopted else "reply_late"), "")
                self.apply(cancels)
            if event.end_stream:
                self.buffers.pop(event.stream_id, None)
        elif isinstance(event, StreamReset):
            rid = self.rid_of_stream.get(event.stream_id)
            if rid is not None:
                self.book.server_cancelled(rid, event.error_code)
                self.on_event(rid, "server_reset", REASONS.get(event.error_code, event.error_code))
        elif isinstance(event, ConnectionTerminated):
            self.on_event("", "connection_terminated", event.reason_phrase)
            self.terminated.set()

    def apply(self, cancels):
        for c in cancels:
            sid = self.stream_of_rid.get(c.request_id)
            if sid is None:
                continue
            if c.reset_upload:
                try:
                    self._quic.reset_stream(sid, c.code)
                except Exception:
                    pass
            if c.stop_reply:
                try:
                    self._quic.stop_stream(sid, c.code)
                except Exception:
                    pass
            self.on_event(c.request_id, "cancelled", REASONS[c.code])
        if cancels:
            self.transmit()

    def refresh_acks(self):
        if self.book.mode == "or":
            return
        for r in self.book.live():
            if not r.upload_acked and r.stream_id is not None and _sender_finished(self._quic, r.stream_id):
                self.book.upload_acknowledged(r.request_id)

    def probe_timeout_ms(self):
        """aioquic's PTO without backoff: smoothed RTT + max(4 * RTT variance, 1 ms)
        + peer max ACK delay (internals, pinned aioquic 1.9.2)."""
        loss = self._quic._loss
        if not loss._rtt_initialized:
            return None
        return (loss._rtt_smoothed + max(4 * loss._rtt_variance, 0.001) + loss.max_ack_delay) * 1000

    def send_request(self, session, rid, tick, now_ms):
        self.refresh_acks()
        if self.book.mode == "or":
            if self.shared_stream is None:
                self.shared_stream = self._quic.get_next_available_stream_id()
            sid, end = self.shared_stream, False
        else:
            sid, end = self._quic.get_next_available_stream_id(), True
        cancels = self.book.sent(rid, tick, now_ms, stream_id=sid, upload_deadline_ms=self.probe_timeout_ms())
        self.apply(cancels)
        self.rid_of_stream.setdefault(sid, rid)
        self.stream_of_rid[rid] = sid
        self._quic.send_stream_data(sid, frame(session, rid, tick, KIND_REQUEST, REQUEST_BYTES), end_stream=end)
        self.transmit()


async def _run_mode(host, port, mode, session, duration_s, tick_parity, log, qlog_dir, start_at, horizon):
    loop = asyncio.get_running_loop()
    book = ClientBook(mode, horizon=horizon)
    rid = 0
    end_at = start_at + duration_s
    conn_no = 0
    last_tick = -1

    while loop.time() < end_at:
        conn_no += 1
        config = QuicConfiguration(is_client=True, alpn_protocols=[ALPN[mode]], verify_mode=ssl.CERT_NONE,
                                   idle_timeout=60.0, server_name="wireless-rtc-probe")
        if qlog_dir is not None:
            config.quic_logger = StreamingQlog(Path(qlog_dir) / mode)
        try:
            ctx = connect(host, port, configuration=config, create_protocol=ClientProtocol)
            proto = await asyncio.wait_for(ctx.__aenter__(), timeout=5)
        except Exception as exc:
            log.write(session, mode, conn_no, "", "", "connect_failed", f"{type(exc).__name__}: {exc}")
            await asyncio.sleep(0.5)
            continue
        log.write(session, mode, conn_no, "", "", "connected", "")

        def on_event(r, what, detail, _conn=conn_no):
            req = book.requests.get(r) if r != "" else None
            log.write(session, mode, _conn, r, "" if req is None else req.tick, what, detail)

        proto.setup(book, on_event)
        try:
            while loop.time() < end_at and not proto.terminated.is_set():
                # next control tick of our parity, strictly after the last one sent
                elapsed = loop.time() - start_at
                tick = max(int(elapsed * 1000 // CONTROL_MS) + 1, last_tick + 1)
                if tick % 2 != tick_parity:
                    tick += 1
                target = start_at + tick * CONTROL_MS / 1000
                while (wait := target - loop.time()) > 0:   # sleep may wake early on Windows
                    await asyncio.sleep(wait)
                if loop.time() >= end_at or proto.terminated.is_set():
                    break
                last_tick = tick
                now_ms = time.perf_counter() * 1000
                proto.apply(book.tick(tick))
                rid += 1
                try:
                    proto.send_request(session, rid, tick, now_ms)
                    log.write(session, mode, conn_no, rid, tick, "sent", proto.stream_of_rid.get(rid, ""))
                except Exception as exc:
                    log.write(session, mode, conn_no, rid, tick, "send_failed", type(exc).__name__)
            await asyncio.sleep(1.0)   # last replies
        finally:
            try:
                await ctx.__aexit__(None, None, None)
            except Exception:
                pass
    return book


async def run_probe(host, port, out_dir, duration_s, modes=("or", "fis"), session=None, qlog=True, horizon=8):
    """Run one connection per mode concurrently; mode i sends on ticks with parity i % 2,
    so the modes' requests interleave 20 ms apart. Writes quic_client.csv (event log)
    and quic_requests.csv (final state of every request)."""
    from wireless_rtc.network.packet_trace import high_resolution_timers
    high_resolution_timers()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    session = session if session is not None else int.from_bytes(os.urandom(4), "big")
    log = EventLog(out_dir / "quic_client.csv")
    loop = asyncio.get_running_loop()
    start_at = loop.time() + 0.5
    try:
        books = await asyncio.gather(*[
            _run_mode(host, port, mode, session, duration_s, i % 2, log,
                      out_dir / "qlog" if qlog else None, start_at, horizon)
            for i, mode in enumerate(modes)])
    finally:
        log.close()
    with open(out_dir / "quic_requests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "request_id", "tick", "sent_ms", "stream_id", "state", "reason",
                    "reply_ms", "latency_ms", "adopted"])
        for mode, book in zip(modes, books):
            for r in book.requests.values():
                lat = None if r.reply_ms is None else r.reply_ms - r.sent_ms
                w.writerow([mode, r.request_id, r.tick, f"{r.sent_ms:.3f}", r.stream_id, r.state, r.reason,
                            "" if r.reply_ms is None else f"{r.reply_ms:.3f}",
                            "" if lat is None else f"{lat:.3f}", int(r.adopted)])
    return session, dict(zip(modes, books))


def check_quic(host, port, timeout=5.0):
    """Handshake once with the probe server; returns the handshake time in ms."""
    async def once():
        config = QuicConfiguration(is_client=True, alpn_protocols=[ALPN["fis"]], verify_mode=ssl.CERT_NONE,
                                   server_name="wireless-rtc-probe")
        start = time.perf_counter()
        async with connect(host, port, configuration=config, wait_connected=True):
            return (time.perf_counter() - start) * 1000

    async def bounded():
        return await asyncio.wait_for(once(), timeout)

    try:
        return run_precise(bounded())
    except Exception as exc:
        raise RuntimeError(f"No QUIC handshake with {host}:{port} ({type(exc).__name__}: {exc})") from None


def summarize_requests(books):
    out = {}
    for mode, book in books.items():
        reqs = list(book.requests.values())
        lat = sorted(r.reply_ms - r.sent_ms for r in reqs if r.reply_ms is not None and r.state == "answered")
        adopted = sorted(r.reply_ms - r.sent_ms for r in reqs if r.adopted)
        q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))] if v else None
        states = defaultdict(int)
        for r in reqs:
            states[r.state + (f":{r.reason}" if r.reason else "")] += 1
        out[mode] = dict(requests=len(reqs), states=dict(states),
                         answered_latency_p50_ms=q(lat, .5), answered_latency_p95_ms=q(lat, .95),
                         answered_latency_p99_ms=q(lat, .99), answered_latency_max_ms=lat[-1] if lat else None,
                         adopted=len(adopted), adopted_latency_p50_ms=q(adopted, .5),
                         adopted_latency_p95_ms=q(adopted, .95))
    return out
