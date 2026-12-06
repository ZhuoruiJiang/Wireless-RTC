"""Discrete-event, logical-time QUIC between a client and a server endpoint.

Two real aioquic QuicConnection objects exchange datagrams through a link model
(TraceLink or a synthetic one); nothing touches sockets or the wall clock. Every
datagram crosses the link, so the client/server boundary is kept even though both
endpoints live in one process (AGENTS.md). Application callbacks run at the
simulated time of the event that triggered them, and applications can schedule
their own events (e.g. "inference finished") on the same clock.

The master clock is in seconds, as aioquic uses: a timer is handled with its own
exact value (converting through milliseconds made a timer look 2e-16 s early to
aioquic, which then ignored it forever). The API takes and returns milliseconds
of trace time.
"""
import heapq
from itertools import count
import ssl

from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.connection import QuicConnection
from aioquic.quic.events import HandshakeCompleted

CLIENT, SERVER = 0, 1
ADDRESSES = (("10.0.0.1", 40000), ("10.0.0.2", 4433))
ALPN = "wrtc-sim"
INF = float("inf")


class PerfectLink:
    """Fixed one-way delay, no loss (handshake and unit tests)."""

    def __init__(self, one_way_ms=12.5):
        self.one_way_ms = one_way_ms

    def fate(self, direction, t_ms):
        return self.one_way_ms


class SimQuic:
    def __init__(self, link, on_client_event, on_server_event, start_ms=0.0, handshake_link=None):
        from wireless_rtc.isr.live_quic import self_signed
        cert, key = self_signed("wireless-rtc-sim")
        common = dict(alpn_protocols=[ALPN], idle_timeout=600.0)
        client_cfg = QuicConfiguration(is_client=True, verify_mode=ssl.CERT_NONE,
                                       server_name="wireless-rtc-sim", **common)
        server_cfg = QuicConfiguration(is_client=False, **common)
        server_cfg.certificate, server_cfg.private_key = cert, key
        self.conns = [QuicConnection(configuration=client_cfg), None]
        self.conns[SERVER] = QuicConnection(
            configuration=server_cfg,
            original_destination_connection_id=self.conns[CLIENT].original_destination_connection_id)
        self.handlers = (on_client_event, on_server_event)
        self.heap = []            # (time_s, order, seq, kind, payload)
        self.seq = count()
        self.last_arrival = [-INF, -INF]   # per sending side, for FIFO delivery
        # Host processing model (calibration against live runs): an endpoint whose Python
        # thread is busy (server: inference holding the GIL; client: the control loop's
        # physics step and encoding) handles datagrams only when it is free again.
        # Optional bottleneck per direction (drop-tail): packet traces carry no bandwidth.
        self.rate_kbps, self.max_queue_ms = None, 200.0
        self.free_at = [-INF, -INF]
        self.busy_from = [-INF, -INF]      # seconds, per endpoint: busy in [from, until)
        self.busy_until = [-INF, -INF]
        self.t = start_ms / 1000  # master clock, seconds
        # Handshake over a clean link just before the episode (the connection is
        # established before the task starts), then switch to the trace.
        self.link = handshake_link or PerfectLink()
        self._reset_stats()
        self._handshake(start_ms / 1000)
        self.link = link
        self._reset_stats()

    @property
    def now(self):
        """Current simulated time in ms."""
        return self.t * 1000

    def _reset_stats(self):
        self.stats = dict(datagrams=[0, 0], dropped=[0, 0], bytes=[0, 0])

    # ---------------------------------------------------------------- internals

    def _handshake(self, start_s):
        self.t = start_s - 1.0
        done = set()
        saved = self.handlers
        self.handlers = (lambda e: done.add(CLIENT) if isinstance(e, HandshakeCompleted) else None,
                         lambda e: done.add(SERVER) if isinstance(e, HandshakeCompleted) else None)
        self.conns[CLIENT].connect(ADDRESSES[SERVER], now=self.t)
        self._flush(CLIENT)
        while len(done) < 2:
            if self._next_s() > start_s:
                raise RuntimeError("QUIC handshake did not complete in the simulated link")
            self._step()
        self._run_until_s(start_s)     # still before the episode: connection events only
        self.handlers = saved

    def _flush(self, side):
        conn = self.conns[side]
        direction = "up" if side == CLIENT else "down"
        for data, _ in conn.datagrams_to_send(now=self.t):
            self.stats["datagrams"][side] += 1
            self.stats["bytes"][side] += len(data)
            queue_s = 0.0
            if self.rate_kbps:                    # bottleneck: drop-tail FIFO at rate_kbps
                start = max(self.t, self.free_at[side])
                if (start - self.t) * 1000 > self.max_queue_ms:
                    self.stats["dropped"][side] += 1
                    continue
                self.free_at[side] = start + len(data) * 8 / (self.rate_kbps * 1000)
                queue_s = self.free_at[side] - self.t
            delay_ms = self.link.fate(direction, self.t * 1000)
            if delay_ms is None:
                self.stats["dropped"][side] += 1
                continue
            delay_ms += queue_s * 1000
            # The real link is FIFO per direction (recorded probes: <0.01 % reordered):
            # a datagram never overtakes one sent earlier in the same direction.
            arrive = max(self.t + delay_ms / 1000, self.last_arrival[side])
            self.last_arrival[side] = arrive
            heapq.heappush(self.heap, (arrive, 1, next(self.seq), "datagram", (1 - side, data)))

    def _next_s(self):
        best = self.heap[0][0] if self.heap else INF
        for conn in self.conns:
            t = conn.get_timer()
            if t is not None and t < best:
                best = t
        return best

    def _step(self):
        """Process the earliest event: an app event or datagram, else a connection timer."""
        timer_side, timer_t = None, INF
        for side, conn in enumerate(self.conns):
            t = conn.get_timer()
            if t is not None and t < timer_t:
                timer_side, timer_t = side, t
        if self.heap and self.heap[0][0] <= timer_t:
            t, _, _, kind, payload = heapq.heappop(self.heap)
            self.t = max(self.t, t)
            if kind == "datagram":
                side, data = payload
                if self.busy_from[side] <= self.t < self.busy_until[side]:   # busy: handle it when free
                    heapq.heappush(self.heap, (self.busy_until[side], 1, next(self.seq), "datagram", payload))
                    return
                self.conns[side].receive_datagram(data, ADDRESSES[1 - side], now=self.t)
                self._drain(side)
            else:
                payload()
                self._flush(CLIENT)
                self._flush(SERVER)
        else:
            self.t = max(self.t, timer_t)
            # Pass the timer's value plus 1 ns. With exactly the timer value, aioquic's
            # time-threshold loss check (sent_time <= now - loss_delay, the timer being
            # sent_time + loss_delay) can fail by one float ulp: nothing is declared lost,
            # the timer is re-armed at the same instant and the simulation spins forever
            # (seen under 3 % random loss). Real time always moves on, so live is unaffected.
            self.conns[timer_side].handle_timer(now=max(self.t, timer_t) + 1e-9)
            self._drain(timer_side)

    def _drain(self, side):
        conn = self.conns[side]
        while (event := conn.next_event()) is not None:
            self.handlers[side](event)
        self._flush(CLIENT)
        self._flush(SERVER)

    def _run_until_s(self, t_s):
        while self._next_s() <= t_s:
            self._step()
        self.t = max(self.t, t_s)

    # ---------------------------------------------------------------- API (ms)

    def next_time(self):
        return self._next_s() * 1000

    def run_until(self, t_ms):
        self._run_until_s(t_ms / 1000)

    def schedule(self, at_ms, callback):
        """Run callback() at simulated time at_ms (application events, e.g. inference done)."""
        heapq.heappush(self.heap, (at_ms / 1000, 0, next(self.seq), "app", callback))

    def client(self):
        return self.conns[CLIENT]

    def server(self):
        return self.conns[SERVER]

    def flush(self):
        """Send whatever the applications queued at the current time."""
        self._flush(CLIENT)
        self._flush(SERVER)

    def probe_timeout_ms(self, side=CLIENT):
        loss = self.conns[side]._loss
        if not loss._rtt_initialized:
            return None
        return (loss._rtt_smoothed + max(4 * loss._rtt_variance, 0.001) + loss.max_ack_delay) * 1000

    def sender_finished(self, side, stream_id):
        stream = self.conns[side]._streams.get(stream_id)
        return stream is None or stream.sender.is_finished
