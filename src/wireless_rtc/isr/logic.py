"""Transport-independent request bookkeeping for SEQ, OR, IS and FIS.

The same rules drive the live QUIC probe and the simulator, so both make the
same cancellation decisions. Nothing here touches sockets or clocks: callers pass
the current time and tell the bookkeeping what happened; the methods return the
cancellations the transport must carry out.

Modes (docs/isr_design.md, section 6):
  "or"     one shared stream, stale data is retransmitted
  "is"     a stream per request (Independent Streams), stale data is retransmitted (ablation)
  "fis"    a stream per request, superseded/expired requests are cancelled
           (Freshness-first Independent Streams)
"""
from dataclasses import dataclass, field

MODES = ("seq", "or", "is", "fis")   # seq: one request in flight, shared stream (scheduling in the caller)

# QUIC application error codes used for RESET_STREAM / STOP_SENDING
SUPERSEDED, EXPIRED, STALE_AT_SERVER, UPLOAD_STUCK, UPLOAD_QUEUED = 0x1, 0x2, 0x3, 0x4, 0x5
REASONS = {SUPERSEDED: "superseded", EXPIRED: "expired", STALE_AT_SERVER: "stale_at_server",
           UPLOAD_STUCK: "upload_stuck", UPLOAD_QUEUED: "upload_queued"}
CONGESTION = ("upload_stuck", "upload_queued")   # cancellations that signal a link below the send rate


@dataclass
class Request:
    request_id: int
    tick: int               # observation tick carried by the request
    sent_ms: float
    stream_id: int | None = None
    state: str = "live"     # live, answered, busy, cancelled, server_cancelled
    reason: str = ""
    reply_ms: float | None = None
    adopted: bool = False
    upload_acked: bool = False


@dataclass(frozen=True)
class Cancel:
    request_id: int
    code: int
    reset_upload: bool      # RESET_STREAM on our sending side (upload not finished)
    stop_reply: bool        # STOP_SENDING for the reply


@dataclass
class ClientBook:
    mode: str
    horizon: int = 8                # actions per chunk
    upload_deadline_ms: float = 40.0
    requests: dict = field(default_factory=dict)
    adopted_tick: int = -10**9     # warm-up requests use negative ticks

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

    @property
    def cancels(self):
        return self.mode == "fis"

    def live(self):
        return [r for r in self.requests.values() if r.state == "live"]

    def sent(self, request_id, tick, now_ms, stream_id=None, upload_deadline_ms=None, unsent=None):
        """Register a new request. Returns cancellations of older stuck uploads (rule 3.2).

        upload_deadline_ms: how long an upload may stay unacknowledged before it counts
        as stuck. Transports pass their probe timeout (smoothed RTT + 4 RTT variance +
        peer max ACK delay); the floor is self.upload_deadline_ms. A fixed 40 ms is too
        tight on a 30 ms RTT path: the ACK of a request's last packet normally arrives
        with the reply, after RTT + inference time.

        unsent: None (legacy rule 3.2: cancel an older upload unacknowledged after the
        deadline), or the ids of requests part of whose upload has not even left the
        sender (still in the transport's send buffer). With it, only those are cancelled:
        freshness first at the bottleneck (round-robin over streams would otherwise
        share it among old and new uploads). An upload that has left but is not yet
        acknowledged is in the network; cancelling it frees nothing and, under random
        loss, discards requests that only wait for one retransmission (live loss3 runs:
        56 % of requests cancelled this way). Hopeless requests still expire (rule 3.3)."""
        out = []
        deadline = max(self.upload_deadline_ms, upload_deadline_ms or 0.0)
        if self.cancels:
            for r in self.live():
                if r.tick >= tick or r.upload_acked:
                    continue
                if unsent is not None:
                    if r.request_id in unsent:
                        out.append(self._cancel(r, UPLOAD_QUEUED, upload_open=True))
                elif now_ms - r.sent_ms >= deadline:
                    out.append(self._cancel(r, UPLOAD_STUCK, upload_open=True))
        self.requests[request_id] = Request(request_id, tick, now_ms, stream_id)
        return out

    def upload_acknowledged(self, request_id):
        r = self.requests.get(request_id)
        if r is not None:
            r.upload_acked = True

    def reply(self, request_id, now_ms, busy=False, usable=True):
        """A reply arrived. Returns (adopted, cancellations). Rules 3.1 and 3.4.

        usable=False: the control loop cannot execute this chunk (e.g. its guidance
        prefix was built on a chunk that is no longer executing, or it expired);
        it is recorded as answered but neither adopted nor allowed to supersede."""
        r = self.requests.get(request_id)
        if r is None or r.state not in ("live",):
            return False, []
        r.reply_ms = now_ms
        r.upload_acked = True
        if busy:
            r.state = "busy"
            return False, []
        r.state = "answered"
        if r.tick <= self.adopted_tick or not usable:
            return False, []          # older than what is executing, or unusable: never adopted
        r.adopted = True
        self.adopted_tick = r.tick
        out = []
        if self.cancels:
            for other in self.live():
                if other.tick < r.tick:
                    out.append(self._cancel(other, SUPERSEDED, upload_open=not other.upload_acked))
        return True, out

    def tick(self, current_tick):
        """Rule 3.3: cancel requests whose chunk can no longer be executed."""
        out = []
        if self.cancels:
            for r in self.live():
                if r.tick + self.horizon <= current_tick:
                    out.append(self._cancel(r, EXPIRED, upload_open=not r.upload_acked))
        return out

    def server_cancelled(self, request_id, code):
        r = self.requests.get(request_id)
        if r is not None and r.state == "live":
            r.state, r.reason = "server_cancelled", REASONS.get(code, f"code{code}")

    def _cancel(self, r, code, upload_open):
        r.state, r.reason = "cancelled", REASONS[code]
        return Cancel(r.request_id, code, reset_upload=upload_open, stop_reply=True)


@dataclass
class ServerBook:
    """Single inference slot, busy rejection, no queue (section 4)."""
    mode: str
    busy: bool = False
    newest_tick: int = -10**9      # warm-up requests use negative ticks
    sending: dict = field(default_factory=dict)   # request_id -> tick of replies in transit

    def arrived(self, tick):
        """Returns "accept", "busy" or "stale" (rule 4.1, FIS only)."""
        if self.mode == "fis" and tick <= self.newest_tick:
            return "stale"
        if self.busy:
            return "busy"
        self.busy = True
        self.newest_tick = max(self.newest_tick, tick)
        return "accept"

    def finished(self, request_id, tick):
        """Inference done, reply about to be sent. Returns request ids whose replies
        must be reset (rule 4.2, FIS only)."""
        self.busy = False
        out = []
        if self.mode == "fis":
            out = [rid for rid, t in self.sending.items() if t < tick]
            for rid in out:
                del self.sending[rid]
        self.sending[request_id] = tick
        return out

    def reply_delivered(self, request_id):
        self.sending.pop(request_id, None)


class CensoredQuantile:
    """Rolling quantile of reply delays where unanswered requests count as
    lower bounds ("at least this long"); section 5.1.

    Each entry is (value_ms, exact). The estimate is the q-quantile of the window
    treating a censored value as its lower bound: exact whenever the censored
    values lie above the estimate, and it rises during an outage.
    """

    def __init__(self, window=8, q=0.5, initial_ms=60.0):
        self.window, self.q, self.initial = window, q, initial_ms
        self.entries = []   # (request_id, value_ms, exact)

    def update(self, books_requests, now_ms):
        """Rebuild from the newest `window` non-busy requests of a ClientBook."""
        rows = []
        for r in sorted(books_requests.values(), key=lambda x: x.sent_ms)[::-1]:
            if r.state == "busy":
                continue
            if r.reply_ms is not None:
                rows.append((r.request_id, r.reply_ms - r.sent_ms, True))
            else:
                rows.append((r.request_id, now_ms - r.sent_ms, False))
            if len(rows) == self.window:
                break
        self.entries = rows

    def estimate(self):
        if not self.entries:
            return self.initial
        values = sorted(v for _, v, _ in self.entries)
        return values[min(len(values) - 1, int(self.q * len(values)))]
