"""Packet-level Wi-Fi trace: independent UDP flows in both directions.

Every packet carries a header with the session, flow, sequence number, fragment
index and the sender's wall-clock send time. Each side logs what it sends and
what it receives, so loss and one-way delay are known per packet and per
direction. Uplink flows go laptop -> server, downlink flows server -> laptop,
on independent schedules (a lost uplink packet never removes a downlink sample).

Clocks: the server is NTP-synchronised; the laptop clock is anchored once to wall
time and then advanced with perf_counter, so it cannot jump during a session.
One-way delays therefore contain a constant offset (plus slow drift) that the
analysis removes with rolling minima.

Wire format (big-endian): magic "WRPT", session u32, flow u8, kind u8,
fragment u16, fragments u16, seq u32, send_ns u64, then padding.
"""
from dataclasses import dataclass
import csv
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time

MAGIC = b"WRPT"
HEADER = struct.Struct("!4sIBBHHIQ")
KIND_DATA, KIND_HELLO, KIND_HELLO_ACK = 0, 1, 2
UP, DOWN = "up", "down"


@dataclass(frozen=True)
class Flow:
    flow_id: int
    name: str
    direction: str      # "up" (laptop -> server) or "down" (server -> laptop)
    period_ms: float
    fragments: int      # datagrams sent back to back per period
    datagram_bytes: int
    offset_ms: float = 0.0


# Small probes resolve link state every 5 ms; request/reply-sized bursts show how
# real RTC traffic (5.6 KB requests, 1.2 KB replies every 40 ms) is treated.
SMALL_FLOWS = (
    Flow(1, "up_small", UP, 5.0, 1, 64),
    Flow(2, "down_small", DOWN, 5.0, 1, 64, offset_ms=2.5),
)
REQUEST_FLOWS = (
    Flow(3, "up_request", UP, 40.0, 5, 1133, offset_ms=1.0),    # 5 x 1133 B = 5665 B
    Flow(4, "down_reply", DOWN, 40.0, 1, 1230, offset_ms=21.0),
)
ALL_FLOWS = SMALL_FLOWS + REQUEST_FLOWS
FLOWS_BY_ID = {f.flow_id: f for f in ALL_FLOWS}


def pack(session, flow_id, kind, fragment, fragments, seq, send_ns, size=0):
    head = HEADER.pack(MAGIC, session, flow_id, kind, fragment, fragments, seq, send_ns)
    return head + os.urandom(max(0, size - HEADER.size))


def unpack(data):
    if len(data) < HEADER.size:
        return None
    magic, session, flow_id, kind, fragment, fragments, seq, send_ns = HEADER.unpack_from(data)
    if magic != MAGIC:
        return None
    return session, flow_id, kind, fragment, fragments, seq, send_ns


class Clock:
    """Wall-clock nanoseconds that advance with perf_counter (no jumps)."""

    def __init__(self):
        self.wall0, self.perf0 = time.time_ns(), time.perf_counter_ns()

    def now(self):
        return self.wall0 + (time.perf_counter_ns() - self.perf0)


def high_resolution_timers():
    """Ask Windows for 1 ms timer resolution (default is ~15.6 ms)."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.WinDLL("winmm").timeBeginPeriod(1)
        except OSError:
            pass


def schedule(flows, duration_s):
    """Yield (offset_ns, flow, seq) for every period of every flow, in time order."""
    import heapq
    heap = [(int(f.offset_ms * 1e6), f.flow_id, 0) for f in flows]
    heapq.heapify(heap)
    end = int(duration_s * 1e9)
    while heap:
        at, flow_id, seq = heapq.heappop(heap)
        if at >= end:
            continue
        flow = FLOWS_BY_ID[flow_id]
        yield at, flow, seq
        heapq.heappush(heap, (int((flow.offset_ms + (seq + 1) * flow.period_ms) * 1e6), flow_id, seq + 1))


class CsvLog:
    FIELDS = ("flow", "seq", "fragment", "send_ns", "recv_ns")

    def __init__(self, path):
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(self.FIELDS)
        self.lock = threading.Lock()
        self.rows = 0

    def write(self, *row):
        with self.lock:
            self.writer.writerow(row)
            self.rows += 1
            if self.rows % 2000 == 0:
                self.file.flush()

    def close(self):
        with self.lock:
            self.file.close()


def _send_schedule(sock, address_of, session, flows, duration_s, clock, sends, stop):
    """Send every scheduled datagram of `flows`; log actual send times."""
    start = time.perf_counter_ns()
    for at, flow, seq in schedule(flows, duration_s):
        target = start + at
        while (now := time.perf_counter_ns()) < target:
            if stop.is_set():
                return
            if target - now > 1_500_000:
                time.sleep(0.001)
        address = address_of()
        for fragment in range(flow.fragments):
            send_ns = clock.now()
            data = pack(session, flow.flow_id, KIND_DATA, fragment, flow.fragments, seq, send_ns, flow.datagram_bytes)
            try:
                if address is not None:
                    sock.sendto(data, address)
                    sends.write(flow.flow_id, seq, fragment, send_ns, "")
                else:
                    sends.write(flow.flow_id, seq, fragment, send_ns, "no_address")
            except OSError as exc:  # e.g. network briefly unreachable while roaming
                sends.write(flow.flow_id, seq, fragment, send_ns, f"error:{type(exc).__name__}")


# --------------------------------------------------------------------------- server

class TraceServer:
    """Serves sessions: logs uplink arrivals, sends downlink flows to the client."""

    def __init__(self, port, log_root, host="0.0.0.0"):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.settimeout(0.5)
        self.log_root = Path(log_root)
        self.clock = Clock()
        self.sessions = {}
        self.stop = threading.Event()

    def _start_session(self, session, address, flow_ids, duration_s):
        folder = self.log_root / f"{session:08x}"
        folder.mkdir(parents=True, exist_ok=True)
        state = dict(address=address, arrivals=CsvLog(folder / "server_arrivals.csv"),
                     sends=CsvLog(folder / "server_sends.csv"), stop=threading.Event(),
                     end=time.time() + duration_s + 30)
        down = [FLOWS_BY_ID[i] for i in flow_ids if FLOWS_BY_ID[i].direction == DOWN]
        sender = threading.Thread(
            target=self._run_down, args=(session, state, down, duration_s), daemon=True)
        state["thread"] = sender
        self.sessions[session] = state
        sender.start()
        print(f"session {session:08x} from {address} flows {flow_ids} for {duration_s:.0f} s", flush=True)

    def _run_down(self, session, state, flows, duration_s):
        _send_schedule(self.sock, lambda: state["address"], session, flows, duration_s,
                       self.clock, state["sends"], state["stop"])
        state["sends"].file.flush()

    def _expire(self):
        now = time.time()
        for session, state in list(self.sessions.items()):
            for log in (state["arrivals"], state["sends"]):   # logs are fetched while a session may still be open
                with log.lock:
                    if not log.file.closed:
                        log.file.flush()
            if now > state["end"]:
                state["stop"].set()
                state["thread"].join(timeout=2)
                state["arrivals"].close()
                state["sends"].close()
                del self.sessions[session]
                print(f"session {session:08x} closed", flush=True)

    def serve_forever(self):
        last_expire = 0
        while not self.stop.is_set():
            if time.time() - last_expire > 1:
                self._expire()
                last_expire = time.time()
            try:
                data, address = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                continue
            recv_ns = self.clock.now()
            head = unpack(data)
            if head is None:
                continue
            session, flow_id, kind, fragment, fragments, seq, send_ns = head
            if kind == KIND_HELLO:
                body = data[HEADER.size:]
                flow_ids = list(body[1:1 + body[0]])
                duration_s = seq  # HELLO carries the duration in the seq field
                if flow_ids and session not in self.sessions:   # no flows = reachability check only
                    self._start_session(session, address, flow_ids, duration_s)
                self.sock.sendto(pack(session, 0, KIND_HELLO_ACK, 0, 1, 0, recv_ns, 64), address)
                continue
            state = self.sessions.get(session)
            if state is None:
                continue
            state["address"] = address  # follow NAT rebinding after a roam
            state["arrivals"].write(flow_id, seq, fragment, send_ns, recv_ns)

    def close(self):
        self.stop.set()
        for state in self.sessions.values():
            state["stop"].set()
            state["thread"].join(timeout=2)
            state["arrivals"].close()
            state["sends"].close()
        self.sessions.clear()
        self.sock.close()


# --------------------------------------------------------------------------- client

def hello(sock, server, session, flows, duration_s, attempts=25):
    """Register a session; returns round-trip ms of the acknowledged HELLO."""
    flow_ids = bytes([len(flows)] + [f.flow_id for f in flows])
    sock.settimeout(0.2)
    for _ in range(attempts):
        start = time.perf_counter()
        sock.sendto(pack(session, 0, KIND_HELLO, 0, 1, int(duration_s), 0, 0) + flow_ids, server)
        try:
            while True:
                data, _ = sock.recvfrom(4096)
                head = unpack(data)
                if head and head[0] == session and head[2] == KIND_HELLO_ACK:
                    return (time.perf_counter() - start) * 1000
        except socket.timeout:
            continue
    raise RuntimeError(f"No answer from packet-trace server {server[0]}:{server[1]} (UDP)")


def run_client(server, flows, duration_s, out_dir, session=None, progress=None, stop=None):
    """Run one trace session from the laptop. Writes client_sends.csv and
    client_arrivals.csv to out_dir; returns the session id."""
    high_resolution_timers()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    session = session if session is not None else int.from_bytes(os.urandom(4), "big")
    stop = stop or threading.Event()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
    hello(sock, server, session, flows, duration_s)
    clock = Clock()
    sends, arrivals = CsvLog(out_dir / "client_sends.csv"), CsvLog(out_dir / "client_arrivals.csv")
    sock.settimeout(0.2)
    done = threading.Event()

    def receive():
        while not done.is_set():
            try:
                data, _ = sock.recvfrom(4096)
            except (socket.timeout, ConnectionResetError):
                continue
            except OSError:
                if done.is_set():
                    return
                continue
            recv_ns = clock.now()
            head = unpack(data)
            if head is None or head[0] != session or head[2] != KIND_DATA:
                continue
            _, flow_id, _, fragment, _, seq, send_ns = head
            arrivals.write(flow_id, seq, fragment, send_ns, recv_ns)

    receiver = threading.Thread(target=receive, daemon=True)
    receiver.start()
    up = [f for f in flows if f.direction == UP]
    reporter = None
    if progress:
        def report():
            started = time.time()
            while not done.wait(30):
                progress(time.time() - started, sends.rows, arrivals.rows)
        reporter = threading.Thread(target=report, daemon=True)
        reporter.start()
    try:
        _send_schedule(sock, lambda: server, session, up, duration_s, clock, sends, stop)
        if not stop.is_set():
            time.sleep(2.0)  # late downlink packets
    finally:
        done.set()
        receiver.join(timeout=2)
        sock.close()
        sends.close()
        arrivals.close()
    return session
