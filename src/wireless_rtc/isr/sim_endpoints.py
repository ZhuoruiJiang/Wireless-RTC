"""Client and server applications over SimQuic, with the rules of isr.logic.

The same transport behaviour as the live probe (isr.live_quic): SEQ/OR use one
shared bidirectional stream, IS/FIS open a stream per request (FIN on request
and reply), FIS cancels superseded/expired/stuck requests with RESET_STREAM and
STOP_SENDING, and the server skips stale requests and resets superseded replies.

Payload objects (observation, chunk) travel next to the byte stream: each frame
carries its real size in bytes, and the object is handed over when the frame's
last byte is delivered, so the transport sees the true message sizes.
"""
from collections import defaultdict
import struct

from aioquic.quic.events import StopSendingReceived, StreamDataReceived, StreamReset

from wireless_rtc.isr.logic import ClientBook, ServerBook, REASONS, STALE_AT_SERVER, SUPERSEDED
from wireless_rtc.isr.sim_quic import CLIENT, SERVER, SimQuic

HEADER = struct.Struct("!IiIB")      # request_id, tick (signed: warm-up ticks are negative), frame bytes, kind
KIND_REQUEST, KIND_REPLY, KIND_BUSY = 1, 2, 3
BUSY_BYTES = 64


def frame(request_id, tick, kind, size):
    size = max(size, 4 + HEADER.size)
    return struct.pack("!I", size - 4) + HEADER.pack(request_id, tick, size, kind) + bytes(size - 4 - HEADER.size)


def take_frames(buffer):
    out = []
    while len(buffer) >= 4:
        length = struct.unpack_from("!I", buffer)[0]
        if len(buffer) < 4 + length:
            break
        rid, tick, _, kind = HEADER.unpack_from(buffer, 4)
        out.append((rid, tick, kind))
        del buffer[:4 + length]
    return out


class SimEndpoints:
    """Owns the SimQuic link, a ClientBook and a ServerBook.

    infer(payload) -> (result, reply_bytes) runs when the server starts an accepted
    request; on_reply(request_id, tick, kind, result, now_ms) -> usable (bool) is
    called on the client when a reply or busy notice arrives.
    """

    def __init__(self, link, mode, infer, on_reply, service_ms=10.0, horizon=8, start_ms=0.0,
                 control_ms=20.0):
        self.mode, self.infer, self.on_reply = mode, infer, on_reply
        self.service_ms, self.control_ms = service_ms, control_ms
        self.book = ClientBook(mode, horizon=horizon)
        self.server_book = ServerBook(mode)
        self.request_payload, self.reply_payload = {}, {}
        self.client_buffers, self.server_buffers = defaultdict(bytearray), defaultdict(bytearray)
        self.stream_of = {}           # request_id -> client stream id
        self.rid_of_stream = {}
        self.shared_stream = None
        self.server_dead = set()      # streams the client cancelled (seen at the server)
        self.log = []                 # (time_ms, side, request_id, event, detail)
        self.counts = defaultdict(int)
        # per request: sent, server_arrival, server_decision, infer_start, infer_end,
        # client_arrival (reply or busy notice), cancelled (client), all in ms
        self.timing = defaultdict(dict)
        self.sim = SimQuic(link, self._client_event, self._server_event, start_ms=start_ms)

    @property
    def shared(self):
        return self.mode in ("seq", "or")

    # ------------------------------------------------------------------ client

    def send(self, request_id, tick, payload, size_bytes):
        """Send a request at the current simulated time."""
        quic, now = self.sim.client(), self.sim.now
        if not self.shared:
            for r in self.book.live():
                if not r.upload_acked and r.stream_id is not None and self.sim.sender_finished(CLIENT, r.stream_id):
                    self.book.upload_acknowledged(r.request_id)
        if self.shared:
            if self.shared_stream is None:
                self.shared_stream = quic.get_next_available_stream_id()
            sid = self.shared_stream
        else:
            sid = quic.get_next_available_stream_id()
        from wireless_rtc.isr.live_quic import _upload_unsent
        # cancel_rule: "legacy" = cancel an older upload unacknowledged after a PTO (rule 3.2);
        #   "queued" = cancel an older upload part of which has not left the sender;
        #   "none" = no upload cancellation (expiry after H ticks still applies)
        rule = getattr(self, "cancel_rule", "legacy")
        unsent = None if rule == "legacy" else [] if rule == "none" else [
            r.request_id for r in self.book.live() if not self.shared and r.stream_id is not None
            and _upload_unsent(quic, r.stream_id)]
        self._apply(self.book.sent(request_id, tick, now, stream_id=sid,
                                   upload_deadline_ms=self.sim.probe_timeout_ms(), unsent=unsent))
        self.stream_of[request_id] = sid
        self.rid_of_stream.setdefault(sid, request_id)
        self.request_payload[request_id] = payload
        self.timing[request_id]["sent"] = now
        quic.send_stream_data(sid, frame(request_id, tick, KIND_REQUEST, size_bytes), end_stream=not self.shared)
        self.counts["requests"] += 1
        self.sim.flush()

    def tick(self, current_tick):
        self._apply(self.book.tick(current_tick))
        self.sim.flush()

    def _apply(self, cancels):
        quic = self.sim.client()
        for c in cancels:
            sid = self.stream_of.get(c.request_id)
            if sid is None:
                continue
            for call, wanted in ((quic.reset_stream, c.reset_upload), (quic.stop_stream, c.stop_reply)):
                if wanted:
                    try:
                        call(sid, c.code)
                    except Exception:
                        pass
            self.counts[f"cancelled_{REASONS[c.code]}"] += 1
            self.timing[c.request_id].setdefault("cancelled", self.sim.now)
            self.log.append((self.sim.now, "client", c.request_id, "cancelled", REASONS[c.code]))

    def _client_event(self, event):
        now = self.sim.now
        if isinstance(event, StreamDataReceived):
            buffer = self.client_buffers[event.stream_id]
            buffer.extend(event.data)
            for rid, tick, kind in take_frames(buffer):
                self.timing[rid].setdefault("client_arrival", now)
                req = self.book.requests.get(rid)
                if req is None or req.state != "live":
                    self.counts["reply_after_cancel"] += 1
                    continue
                busy = kind == KIND_BUSY
                result = self.reply_payload.pop(rid, None)
                usable = self.on_reply(rid, tick, "busy" if busy else "reply", result, now)
                adopted, cancels = self.book.reply(rid, now, busy=busy, usable=bool(usable))
                self.counts["busy" if busy else ("adopted" if adopted else "not_adopted")] += 1
                self._apply(cancels)
            if event.end_stream:
                self.client_buffers.pop(event.stream_id, None)
        elif isinstance(event, StreamReset):
            rid = self.rid_of_stream.get(event.stream_id)
            if rid is not None and not self.shared:
                self.book.server_cancelled(rid, event.error_code)
                self.counts[f"server_{REASONS.get(event.error_code, event.error_code)}"] += 1

    # ------------------------------------------------------------------ server

    def _server_event(self, event):
        if isinstance(event, StreamDataReceived):
            buffer = self.server_buffers[event.stream_id]
            buffer.extend(event.data)
            for rid, tick, kind in take_frames(buffer):
                if kind == KIND_REQUEST:
                    self._arrived(event.stream_id, rid, tick)
            if event.end_stream:
                self.server_buffers.pop(event.stream_id, None)
        elif isinstance(event, (StreamReset, StopSendingReceived)):
            self.server_dead.add(event.stream_id)
            self.server_buffers.pop(event.stream_id, None)
            for rid, sid in self.stream_of.items():
                if sid == event.stream_id:
                    self.server_book.reply_delivered(rid)

    def _arrived(self, stream_id, rid, tick):
        decision = self.server_book.arrived(tick)
        self.counts[f"server_{decision}"] += 1
        self.timing[rid].update(server_arrival=self.sim.now, server_decision=decision)
        quic = self.sim.server()
        if decision == "stale":
            try:
                quic.reset_stream(stream_id, STALE_AT_SERVER)
            except Exception:
                pass
            self.sim.flush()
        elif decision == "busy":
            quic.send_stream_data(stream_id, frame(rid, tick, KIND_BUSY, BUSY_BYTES), end_stream=not self.shared)
            self.sim.flush()
        else:
            payload = self.request_payload.pop(rid, None)
            result, size = self.infer(payload)
            self.counts["inferences"] += 1
            self.timing[rid].update(infer_start=self.sim.now, infer_end=self.sim.now + self.service_ms)
            block = getattr(self, "server_block_frac", 0.0)   # share of inference holding the GIL
            if block > 0:
                self.sim.busy_from[1] = self.sim.now / 1000
                self.sim.busy_until[1] = (self.sim.now + block * self.service_ms) / 1000
            self.sim.schedule(self.sim.now + self.service_ms, lambda: self._finish(stream_id, rid, tick, result, size))

    def _finish(self, stream_id, rid, tick, result, size):
        quic = self.sim.server()
        for other in list(self.server_book.sending):
            if self.sim.sender_finished(SERVER, self.stream_of.get(other, -1)):
                self.server_book.reply_delivered(other)
        superseded = self.server_book.finished(rid, tick)
        for other in ([] if getattr(self, "keep_superseded_replies", False) else superseded):
            try:
                quic.reset_stream(self.stream_of[other], SUPERSEDED)
            except Exception:
                pass
            self.counts["server_reply_reset"] += 1
        if stream_id in self.server_dead:
            self.server_book.reply_delivered(rid)
            self.counts["server_reply_skipped"] += 1
            return
        self.reply_payload[rid] = result
        try:
            quic.send_stream_data(stream_id, frame(rid, tick, KIND_REPLY, size), end_stream=not self.shared)
            self.timing[rid]["reply_sent"] = self.sim.now
        except Exception:
            self.counts["server_send_failed"] += 1

    # ------------------------------------------------------------------ time

    def advance(self, t_ms):
        self.sim.run_until(t_ms)

    def transport_stats(self):
        s = self.sim.stats
        return dict(datagrams_up=s["datagrams"][CLIENT], datagrams_down=s["datagrams"][SERVER],
                    dropped_up=s["dropped"][CLIENT], dropped_down=s["dropped"][SERVER],
                    bytes_up=s["bytes"][CLIENT], bytes_down=s["bytes"][SERVER])
