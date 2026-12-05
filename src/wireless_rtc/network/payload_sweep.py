"""One-session network measurement: payload sizes, request cadence, 20 ms stream.

Phase "sizes": serial echo probes whose request and response sizes emulate the
policy traffic of interest (Kinetix state/JSON, pi0.5 with compressed or raw camera
images). Conditions are interleaved in rounds, with the order rotated every
round, so every size sees the same changing radio conditions.

Phase "cadence": Kinetix-sized serial requests at different request rates (e.g.
every 20, 100 and 500 ms) in alternating blocks, with the ICMP pingers paused so
the radio really idles between requests. Tests whether slow responses depend on
how often the robot asks.

Phase "stream": a request every `period_ms`, alternating over independent TCP
connections (one SSH tunnel process each), without waiting for responses. The
send loop never blocks: a slot whose connection is down or still busy sending is
recorded as skipped, and slots missed after a stall are recorded as late instead
of being sent in a burst. Rows are written as soon as they are final, so an
interrupt loses at most the requests still in flight.

All phases log Windows Wi-Fi telemetry per request; TCP retransmission, interface
byte, CPU and AC-power counters every few seconds; and ICMP echoes to the first
router on the path to the server that answers ping (and to the server if it
answers). Environment snapshots are taken before and after, outside the
measurement, and the WLAN event log of the session is saved, with personal
identifiers removed. A preflight check verifies every port and the server version
before anything is measured. The server only needs the probe operation (`serve`
without a checkpoint), from a version that supports `response_bytes`, reports its
timestamps and serves connections concurrently.
"""
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
import platform
import queue
import socket
import statistics
import subprocess
import threading
import time

from wireless_rtc.network.host_probes import (IcmpPinger, environment_snapshot, pick_ping_targets,
                                              resolve_ipv4, route_snapshot, wlan_events, write_snapshot)
from wireless_rtc.network.transport import RPCClient
from wireless_rtc.network.wifi import WIFI_FIELDS, WifiSampler
from wireless_rtc.prediction.rolling import quantile
from wireless_rtc.protocol.messages import incompressible_text, receive_message, send_message

SERVER_FIELDS = ["server_ms", "server_recv_wall_ns", "server_reply_wall_ns"]
SERIAL_FIELDS = ["request_bytes", "response_bytes", "wall_time_ns", "request_start_monotonic_ns",
                 "start_perf_ns", "end_perf_ns", "status", "actual_ms", "first_after_connect"] + SERVER_FIELDS + ["error"]
SIZE_FIELDS = ["round", "condition", "index_in_round"] + SERIAL_FIELDS + WIFI_FIELDS + ["wifi_age_ms"]
CADENCE_FIELDS = ["block", "period_ms"] + SERIAL_FIELDS + WIFI_FIELDS + ["wifi_age_ms"]
STREAM_FIELDS = ["seq", "connection", "scheduled_perf_ns", "send_perf_ns", "send_monotonic_ns", "send_wall_time_ns",
                 "recv_perf_ns", "status", "actual_ms", "outstanding_on_connection", "first_after_connect"] + \
                SERVER_FIELDS + ["error"] + WIFI_FIELDS + ["wifi_age_ms"]
THRESHOLDS_MS = (80, 160)
SKIPPED = ("skipped_down", "skipped_busy", "skipped_late")


def _wire_size(message):
    return len(json.dumps(message, allow_nan=False).encode("utf-8")) + 1


def probe_fields(request_bytes, response_bytes):
    """Probe fields whose full request message is about `request_bytes` long."""
    response_payload = max(0, response_bytes - 140)  # ids, status and server timestamps
    base = dict(request_id=0, operation="probe", payload="", hold_ms=0, response_bytes=response_payload)
    payload = max(0, request_bytes - _wire_size(base))
    return dict(payload=incompressible_text(payload), hold_ms=0, response_bytes=response_payload)


def _server_fields(response):
    return {k: response.get(k) for k in SERVER_FIELDS}


class CounterSampler:
    """Every `interval_s`: cumulative TCPv4 segments/retransmissions, all-interface bytes,
    CPU load and AC status (raw performance counters; locale independent, no admin)."""

    COMMAND = ["powershell", "-NoProfile", "-Command",
               "$c=Get-CimInstance Win32_PerfRawData_Tcpip_TCPv4; "
               "$n=Get-CimInstance Win32_PerfRawData_Tcpip_NetworkInterface | "
               "Measure-Object -Property BytesReceivedPersec,BytesSentPersec -Sum; "
               "$p=(Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter \"Name='_Total'\").PercentProcessorTime; "
               "$b=(Get-CimInstance Win32_Battery | Select-Object -First 1).BatteryStatus; if (-not $b) {$b=-1}; "
               "\"$($c.SegmentsSentPersec) $($c.SegmentsRetransmittedPersec) $($n[0].Sum) $($n[1].Sum) $p $b\""]
    FIELDS = ["read_monotonic_ns", "wall_time_ns", "segments_sent", "segments_retransmitted",
              "interface_bytes_received", "interface_bytes_sent", "cpu_pct", "battery_status", "error"]

    def __init__(self, path, interval_s=5):
        self.path, self.interval_s = path, interval_s
        self.enabled = platform.system() == "Windows"
        self.stop = threading.Event()

    def _poll(self):
        row = dict(error="")
        try:
            out = subprocess.run(self.COMMAND, capture_output=True, text=True, timeout=15,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.split()
            row.update(segments_sent=int(out[0]), segments_retransmitted=int(out[1]),
                       interface_bytes_received=int(float(out[2])), interface_bytes_sent=int(float(out[3])),
                       cpu_pct=float(out[4]), battery_status=int(out[5]))  # battery 2 = on AC, -1 = no battery
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        row.update(read_monotonic_ns=time.monotonic_ns(), wall_time_ns=time.time_ns())  # when the values were read
        self.writer.writerow(row)
        self.file.flush()

    def _run(self):
        while not self.stop.wait(self.interval_s):
            self._poll()

    def __enter__(self):
        if self.enabled:
            self.file = self.path.open("w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.file, fieldnames=self.FIELDS)
            self.writer.writeheader()
            self._poll()
            self.thread = threading.Thread(target=self._run, name="counters", daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        if self.enabled:
            self.stop.set()
            self.thread.join()
            self._poll()
            self.file.close()


def _sleep_until(deadline_ns):
    """Deadline in time.perf_counter_ns() units (monotonic_ns is ~15 ms coarse on Windows)."""
    remaining = (deadline_ns - time.perf_counter_ns()) / 1e9
    if remaining > 0:
        time.sleep(remaining)


def preflight(host, ports, timeout=5):
    """Fail fast, before any measurement, if a tunnel is down or the server is too old."""
    problems = []
    for port in sorted(set(ports)):
        try:
            with RPCClient(host, port, timeout) as client:
                response, _ = client.request("probe", payload="x", response_bytes=1000)
                if len(response.get("payload", "")) != 1000 or "server_recv_wall_ns" not in response:
                    problems.append(f"port {port}: server is an old version (pull branch "
                                    "final-network-experiments on the server and restart serve)")
        except (OSError, EOFError, ValueError) as exc:
            problems.append(f"port {port}: {type(exc).__name__}: {exc} (tunnel or server not running?)")
    if not problems and len(ports) > 1:
        try:
            with RPCClient(host, ports[0], timeout) as slow, RPCClient(host, ports[1], timeout) as fast:
                holder = threading.Thread(target=lambda: slow.request("probe", hold_ms=600))
                holder.start()
                time.sleep(0.05)
                _, elapsed = fast.request("probe", payload="x")
                holder.join()
                if elapsed > 400:
                    problems.append("server does not serve two connections at once (old version?)")
        except (OSError, EOFError, ValueError) as exc:
            problems.append(f"concurrency check: {type(exc).__name__}: {exc}")
    if problems:
        raise OSError("Preflight failed: " + "; ".join(problems))


class _SerialProber:
    """One request at a time on one connection; reconnects after any failure."""

    def __init__(self, host, port, timeout, telemetry):
        self.host, self.port, self.timeout, self.telemetry = host, port, timeout, telemetry
        self.client, self.fresh = None, False

    def warm(self, fields, count):
        for _ in range(count):
            self.probe(fields)

    def probe(self, fields):
        """Return a row with timings; never raises for network errors."""
        row = dict(request_bytes=None, response_bytes=None, wall_time_ns=time.time_ns(), error="")
        if self.telemetry is not None:
            row.update(self.telemetry.snapshot())
        row["request_start_monotonic_ns"] = time.monotonic_ns()
        row["start_perf_ns"] = time.perf_counter_ns()
        try:
            if self.client is None:
                self.client, self.fresh = RPCClient(self.host, self.port, self.timeout), True
            row["first_after_connect"], self.fresh = self.fresh, False
            row["request_bytes"] = _wire_size(dict(request_id=self.client.counter, operation="probe", **fields))
            response, elapsed = self.client.request("probe", **fields)
            row.update(status="ok", actual_ms=elapsed, response_bytes=_wire_size(response), **_server_fields(response))
        except (OSError, EOFError, ValueError) as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
            if self.client is not None:
                self.client.close()
                self.client = None  # never reuse a timed-out stream
        row["end_perf_ns"] = time.perf_counter_ns()
        return row

    def close(self):
        if self.client is not None:
            self.client.close()


def run_sizes(host, port, conditions, duration_s, period_ms, per_round, timeout, telemetry, writer, warmup=3):
    prober = _SerialProber(host, port, timeout, telemetry)
    try:
        for condition in conditions:  # warm up every size before the clock starts (errors tolerated)
            prober.warm(probe_fields(condition["request_bytes"], condition["response_bytes"]), warmup)
        started = time.perf_counter_ns()
        end = started + duration_s * 1e9
        next_start = started
        round_index = 0
        while time.perf_counter_ns() < end:
            shift = round_index % len(conditions)
            for condition in conditions[shift:] + conditions[:shift]:
                fields = probe_fields(condition["request_bytes"], condition["response_bytes"])
                for index in range(per_round):
                    if time.perf_counter_ns() >= end:
                        break
                    _sleep_until(next_start)
                    row = prober.probe(fields)
                    writer(dict(round=round_index, condition=condition["name"], index_in_round=index, **row))
                    # Start-to-start period; a slow response delays only the next start.
                    next_start = max(row["start_perf_ns"] + period_ms * 1e6, time.perf_counter_ns())
            round_index += 1
            print(f"  sizes: round {round_index} done ({(time.perf_counter_ns()-started)/1e9:.0f}/{duration_s:.0f} s)",
                  flush=True)
    finally:
        prober.close()


def run_cadence(host, port, cadence, duration_s, timeout, telemetry, writer, warmup=3):
    """Same request size at different request rates, in alternating blocks."""
    fields = probe_fields(cadence["request_bytes"], cadence["response_bytes"])
    prober = _SerialProber(host, port, timeout, telemetry)
    try:
        prober.warm(fields, warmup)
        started = time.perf_counter_ns()
        end = started + duration_s * 1e9
        block = 0
        while time.perf_counter_ns() < end:
            period_ms = cadence["periods_ms"][block % len(cadence["periods_ms"])]
            block_end = min(end, time.perf_counter_ns() + cadence["block_s"] * 1e9)
            next_start = time.perf_counter_ns()
            while time.perf_counter_ns() < block_end:
                _sleep_until(next_start)
                row = prober.probe(fields)
                writer(dict(block=block, period_ms=period_ms, **row))
                next_start = max(row["start_perf_ns"] + period_ms * 1e6, time.perf_counter_ns())
            block += 1
            print(f"  cadence: block {block} ({period_ms} ms) done ({(time.perf_counter_ns()-started)/1e9:.0f}/{duration_s:.0f} s)",
                  flush=True)
    finally:
        prober.close()


class _StreamConnection:
    """One TCP connection of the stream: reconnects in the background, sends from its own
    thread (so a stalled tunnel never blocks the scheduler) and reads responses."""

    def __init__(self, index, host, port, on_final, events):
        self.index, self.host, self.port = index, host, port
        self.on_final, self.events = on_final, events
        self.lock = threading.Lock()
        self.pending = {}                    # seq -> row, sent and awaiting a response
        self.outbox = queue.Queue(maxsize=1)  # at most one message waiting to be sent
        self.sending = False
        self.sock = None
        self.fresh = False
        self.stop = threading.Event()
        threading.Thread(target=self._keep_connected, name=f"stream-connect-{index}", daemon=True).start()
        threading.Thread(target=self._send_loop, name=f"stream-send-{index}", daemon=True).start()

    def _event(self, kind, detail=""):
        self.events.append(dict(wall_time_ns=time.time_ns(), perf_ns=time.perf_counter_ns(),
                                connection=self.index, event=kind, detail=detail))

    def _keep_connected(self):
        while not self.stop.is_set():
            if self.sock is None:
                try:
                    sock = socket.create_connection((self.host, self.port), timeout=3)
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sock.settimeout(None)
                    rfile, wfile = sock.makefile("rb"), sock.makefile("wb")
                    with self.lock:
                        self.sock, self.wfile, self.fresh = sock, wfile, True
                    threading.Thread(target=self._read_loop, args=(sock, rfile), daemon=True).start()
                    self._event("connected")
                except OSError as exc:
                    self._event("connect_failed", f"{type(exc).__name__}: {exc}")
            self.stop.wait(1)

    def _drop(self, sock, reason):
        with self.lock:
            if self.sock is not sock:
                return
            self.sock = None
            lost = list(self.pending.values())
            self.pending.clear()
        try:
            sock.close()
        except OSError:
            pass
        self._event("lost", reason)
        for row in lost:
            row.update(status="error", error=f"connection lost: {reason}")
            self.on_final(row)

    def _read_loop(self, sock, rfile):
        try:
            while True:
                response = receive_message(rfile)
                now = time.perf_counter_ns()
                with self.lock:
                    row = self.pending.pop(response.get("request_id"), None)
                if row is not None:
                    ok = response.get("status") == "ok"
                    row.update(recv_perf_ns=now, status="ok" if ok else "error",
                               actual_ms=(now - row["send_perf_ns"]) / 1e6 if ok else None,
                               error="" if ok else response.get("error", "server error"), **_server_fields(response))
                    self.on_final(row)
        except (OSError, EOFError, ValueError) as exc:
            self._drop(sock, f"{type(exc).__name__}: {exc}")

    def _send_loop(self):
        while not self.stop.is_set():
            try:
                sock, message, row = self.outbox.get(timeout=0.2)
            except queue.Empty:
                continue
            self.sending = True
            try:
                row["send_perf_ns"] = time.perf_counter_ns()
                row["send_monotonic_ns"], row["send_wall_time_ns"] = time.monotonic_ns(), time.time_ns()
                with self.lock:
                    current = self.sock is sock
                    if current:
                        self.pending[row["seq"]] = row
                if not current:
                    row.update(status="error", error="connection lost before send")
                    self.on_final(row)
                    continue
                send_message(self.wfile, message)
            except OSError as exc:
                self._drop(sock, f"send: {type(exc).__name__}: {exc}")
            finally:
                self.sending = False

    def submit(self, row, message):
        """Queue a send without blocking. Returns None if queued, else the skip status."""
        with self.lock:
            sock, fresh = self.sock, self.fresh
            if sock is None:
                return "skipped_down"
            row["outstanding_on_connection"] = len(self.pending)
        if self.sending or not self.outbox.empty():
            return "skipped_busy"
        row["first_after_connect"] = fresh
        try:
            self.outbox.put_nowait((sock, message, row))
        except queue.Full:
            return "skipped_busy"
        with self.lock:
            self.fresh = False
        return None

    def expire(self, older_than_perf_ns, status, error):
        with self.lock:
            stale = [s for s, r in self.pending.items() if r["send_perf_ns"] < older_than_perf_ns]
            rows = [self.pending.pop(s) for s in stale]
        for row in rows:
            row.update(status=status, error=error)
            self.on_final(row)

    def close(self):
        self.stop.set()
        with self.lock:
            sock, self.sock = self.sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()


def run_stream(host, ports, duration_s, period_ms, request_bytes, response_bytes, timeout, telemetry, writer):
    """Send every `period_ms`, alternating over independent connections, without waiting."""
    fields = probe_fields(request_bytes, response_bytes)
    write_lock = threading.Lock()
    counts = dict(written=0)

    def final(row):
        with write_lock:
            writer(row)
            counts["written"] += 1

    events = []
    connections = [_StreamConnection(i, host, port, final, events) for i, port in enumerate(ports)]
    deadline = time.perf_counter_ns() + 5e9
    while time.perf_counter_ns() < deadline and any(c.sock is None for c in connections):
        time.sleep(0.05)
    if any(c.sock is None for c in connections):
        for c in connections:
            c.close()
        raise OSError(f"Stream connections failed: {[e for e in events if e['event'] == 'connect_failed'][-2:]}")
    started = time.perf_counter_ns()
    period_ns = period_ms * 1e6
    seq = 0
    try:
        while time.perf_counter_ns() - started < duration_s * 1e9:
            scheduled = started + seq * period_ns
            _sleep_until(scheduled)
            index = seq % len(connections)
            row = dict(seq=seq, connection=index, scheduled_perf_ns=int(scheduled), status="pending", error="")
            if time.perf_counter_ns() - scheduled > period_ns:
                row.update(status="skipped_late", error="scheduler more than one period late")
                final(row)
            else:
                if telemetry is not None:
                    row.update(telemetry.snapshot())
                message = dict(request_id=seq, operation="probe", **fields)
                skipped = connections[index].submit(row, message)
                if skipped:
                    row.update(status=skipped)
                    final(row)
            for conn in connections:
                conn.expire(time.perf_counter_ns() - timeout * 1e9, "timeout", f"no response within {timeout} s")
            seq += 1
            if seq % 1500 == 0:
                print(f"  stream: {seq} slots ({(time.perf_counter_ns()-started)/1e9:.0f}/{duration_s:.0f} s)",
                      flush=True)
    finally:
        print("  stream: waiting for the last responses (Ctrl+C again to skip)...", flush=True)
        try:
            drain_until = time.perf_counter_ns() + timeout * 1e9
            while time.perf_counter_ns() < drain_until and any(c.pending or c.sending for c in connections):
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        for conn in connections:
            conn.close()
            conn.expire(math.inf, "error", "no response before the stream ended")
            while not conn.outbox.empty():  # queued but never sent
                _, _, row = conn.outbox.get_nowait()
                row.update(status="error", error="not sent before the stream ended")
                final(row)
    return dict(slots=seq, rows_written=counts["written"], events=events)


def _quantiles(values):
    if not values:
        return dict(n=0)
    return dict(n=len(values), p50_ms=quantile(values, .5), p90_ms=quantile(values, .9),
                p95_ms=quantile(values, .95), p99_ms=quantile(values, .99), max_ms=max(values),
                **{f"over_{t}ms_pct": 100 * sum(v > t for v in values) / len(values) for t in THRESHOLDS_MS})


def _read(path):
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(output):
    output = Path(output)
    summary = {}
    rows = _read(output / "sizes.csv")
    if rows:
        by_condition = {}
        for row in rows:
            by_condition.setdefault(row["condition"], []).append(row)
        summary["sizes"] = {}
        for name, items in by_condition.items():
            sizes = [int(r["request_bytes"]) for r in items if r["request_bytes"]]
            summary["sizes"][name] = dict(errors=sum(r["status"] != "ok" for r in items),
                                          mean_request_bytes=statistics.mean(sizes) if sizes else None,
                                          **_quantiles([float(r["actual_ms"]) for r in items if r["status"] == "ok"]))
    rows = _read(output / "cadence.csv")
    if rows:
        by_period = {}
        for row in rows:
            by_period.setdefault(int(row["period_ms"]), []).append(row)
        summary["cadence"] = {f"{period}ms": dict(errors=sum(r["status"] != "ok" for r in items),
                                                  **_quantiles([float(r["actual_ms"]) for r in items if r["status"] == "ok"]))
                              for period, items in sorted(by_period.items())}
    rows = _read(output / "stream.csv")
    stream_rows = None
    if rows:
        stream_rows = rows = sorted(rows, key=lambda r: int(r["seq"]))
        # RTT per slot: None = not sent (skipped), inf = sent but no response.
        rtt = [None if r["status"] in SKIPPED else (float(r["actual_ms"]) if r["status"] == "ok" else math.inf)
               for r in rows]
        sent = [v for v in rtt if v is not None]
        stream = dict(slots=len(rows), **{s: sum(r["status"] == s for r in rows) for s in SKIPPED},
                      no_response=sum(v == math.inf for v in sent),
                      first_after_connect=sum(r.get("first_after_connect") == "True" for r in rows),
                      **_quantiles([v for v in sent if v < math.inf]))
        for t in THRESHOLDS_MS:
            slow = [None if v is None else v > t for v in rtt]
            valid = [s for s in slow if s is not None]
            stream[f"p_slow_{t}ms_pct"] = 100 * sum(valid) / len(valid) if valid else None
            # lag 1: the slot one period earlier, i.e. on the OTHER connection (independence test);
            # lag 2: the previous slot on the SAME connection (inflated by head-of-line blocking).
            for lag in (1, 2):
                after = [slow[i] for i in range(lag, len(slow))
                         if slow[i] is not None and slow[i - lag] is True]
                stream[f"p_slow_{t}ms_given_lag{lag}_slow_pct"] = 100 * sum(after) / len(after) if after else None
                stream[f"n_pairs_{t}ms_lag{lag}"] = len(after)
        summary["stream"] = stream
    pings = {}
    for path in sorted(output.glob("ping_*.csv")):
        prow = _read(path) or []
        ok = [float(r["rtt_ms"]) for r in prow if r["status"] == "ok"]
        entry = dict(sent=len(prow), lost=len(prow) - len(ok), **_quantiles(ok))
        if stream_rows and prow:
            # Max ping RTT among echoes SENT while a stream request was in flight
            # ([send, receive]); lost echoes count as slow. Compare slow vs all requests.
            import bisect
            echoes = sorted((int(r["send_perf_ns"]), float(r["rtt_ms"]) if r["status"] == "ok" else math.inf)
                            for r in prow)
            times = [t for t, _ in echoes]

            def worst(row):
                start = int(row["send_perf_ns"])
                stop = int(row["recv_perf_ns"]) if row.get("recv_perf_ns") else start + 1_000_000_000
                lo, hi = bisect.bisect_left(times, start), bisect.bisect_right(times, stop)
                return max((v for _, v in echoes[lo:hi]), default=None)

            sent_rows = [r for r in stream_rows if r.get("send_perf_ns") and r["status"] not in SKIPPED]
            slow = [worst(r) for r in sent_rows if r["status"] != "ok" or float(r["actual_ms"]) > 80]
            sample = [worst(r) for r in sent_rows[::10]]
            frac = lambda xs: (100 * sum(x > 50 for x in xs if x is not None) / max(1, sum(x is not None for x in xs)),
                               sum(x is not None for x in xs))
            entry["ping_over_50ms_during_any_request_pct"], entry["n_any"] = frac(sample)
            entry["ping_over_50ms_during_slow_request_pct"], entry["n_slow_with_ping"] = frac(slow)
        pings[path.stem.replace("ping_", "")] = entry
    if pings:
        summary["ping"] = pings
    rows = [r for r in (_read(output / "counters.csv") or []) if r.get("segments_sent")]
    if len(rows) >= 2:
        sent_segments = int(rows[-1]["segments_sent"]) - int(rows[0]["segments_sent"])
        retrans = int(rows[-1]["segments_retransmitted"]) - int(rows[0]["segments_retransmitted"])
        cpu = [float(r["cpu_pct"]) for r in rows if r.get("cpu_pct")]
        summary["counters"] = dict(segments_sent=sent_segments, segments_retransmitted=retrans,
                                   retransmitted_pct=100 * retrans / sent_segments if sent_segments else None,
                                   cpu_pct_median=statistics.median(cpu) if cpu else None,
                                   cpu_pct_max=max(cpu) if cpu else None,
                                   on_ac_all_session=all(r.get("battery_status") in ("2", "-1") for r in rows),
                                   note="Whole machine, all TCP traffic and interfaces")
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_payload_sweep(host, port, output, plan, *, phases=("sizes", "cadence", "stream"), stream_ports=None,
                      sizes_duration_s=300, cadence_duration_s=240, stream_duration_s=360, timeout=10,
                      wifi=True, wifi_interface=None, wifi_interval_ms=500, ssh_host=None, ping=True,
                      ping_interval_ms=100, snapshots=True, notes="", run_metadata=None):
    output = Path(output)
    stream_ports = stream_ports or [port, port + 1]
    print("Preflight: checking tunnels and server version...", flush=True)
    preflight(host, [port] + list(stream_ports) if "stream" in phases else [port], timeout=min(timeout, 5))
    output.mkdir(parents=True, exist_ok=False)
    server_ip = resolve_ipv4(ssh_host) if ssh_host else None
    manifest = dict(kind="payload_sweep", status="running", host=host, port=port, stream_ports=stream_ports,
                    ssh_host=ssh_host, ssh_host_ip=server_ip, plan=plan, phases=list(phases),
                    sizes_duration_s=sizes_duration_s, cadence_duration_s=cadence_duration_s,
                    stream_duration_s=stream_duration_s, timeout=timeout, notes=notes,
                    platform=platform.platform(), wifi=dict(enabled=wifi, interface=wifi_interface,
                                                            interval_ms=wifi_interval_ms),
                    note=("Echo probes with random (incompressible) payloads emulate traffic sizes; no policy "
                          "inference. Stream requests alternate over independent connections (one SSH "
                          "process per port). Pingers are paused during the cadence phase."),
                    started_wall_time_ns=time.time_ns(), **(run_metadata or {}))
    save = lambda: (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save()
    session_started = time.time()
    if snapshots:
        print("Snapshot before measurement (about 30 s)...", flush=True)
        before = environment_snapshot()
        before["route_to_server"] = route_snapshot(server_ip)
        write_snapshot(output / "environment_before.json", before)
    targets = pick_ping_targets(server_ip) if (ping and server_ip) else {}
    manifest["ping_targets"] = targets
    save()
    print(f"Ping targets: {targets or 'none'}", flush=True)
    sampler = WifiSampler(output / "wifi.csv", wifi_interface, wifi_interval_ms) if wifi else None
    pingers = [IcmpPinger(output / f"ping_{name}.csv", ip, ping_interval_ms) for name, ip in targets.items()]
    try:
        with (sampler if sampler is not None else nullcontext()) as telemetry, CounterSampler(output / "counters.csv"):
            for pinger in pingers:
                pinger.__enter__()
            try:
                for phase in phases:
                    manifest.setdefault("phase_start_wall_time_ns", {})[phase] = time.time_ns()
                    save()
                    for pinger in pingers:  # keep the radio idle between cadence requests
                        pinger.paused.set() if phase == "cadence" else pinger.paused.clear()
                    if phase == "sizes":
                        print(f"Phase sizes: {len(plan['conditions'])} conditions, {sizes_duration_s:.0f} s", flush=True)
                        with (output / "sizes.csv").open("w", newline="", encoding="utf-8") as f:
                            w = csv.DictWriter(f, fieldnames=SIZE_FIELDS)
                            w.writeheader()
                            run_sizes(host, port, plan["conditions"], sizes_duration_s, plan["period_ms"],
                                      plan["requests_per_condition_per_round"], timeout, telemetry,
                                      lambda row: (w.writerow(row), f.flush()))
                    elif phase == "cadence":
                        c = plan["cadence"]
                        print(f"Phase cadence: periods {c['periods_ms']} ms, {cadence_duration_s:.0f} s (pings paused)",
                              flush=True)
                        with (output / "cadence.csv").open("w", newline="", encoding="utf-8") as f:
                            w = csv.DictWriter(f, fieldnames=CADENCE_FIELDS)
                            w.writeheader()
                            run_cadence(host, port, c, cadence_duration_s, timeout, telemetry,
                                        lambda row: (w.writerow(row), f.flush()))
                    elif phase == "stream":
                        s = plan["stream"]
                        print(f"Phase stream: every {s['period_ms']} ms over ports {stream_ports}, "
                              f"{stream_duration_s:.0f} s", flush=True)
                        with (output / "stream.csv").open("w", newline="", encoding="utf-8") as f:
                            w = csv.DictWriter(f, fieldnames=STREAM_FIELDS)
                            w.writeheader()
                            written = [0]

                            def write_stream(row):
                                w.writerow(row)
                                written[0] += 1
                                if written[0] % 200 == 0:
                                    f.flush()

                            manifest["stream_result"] = run_stream(
                                host, stream_ports, stream_duration_s, s["period_ms"], s["request_bytes"],
                                s["response_bytes"], timeout, telemetry, write_stream)
            finally:
                for pinger in pingers:
                    pinger.__exit__(None, None, None)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                        error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["ended_wall_time_ns"] = time.time_ns()
        save()
        try:
            if snapshots:
                print("Snapshot after measurement...", flush=True)
                after = environment_snapshot()
                after["route_to_server"] = route_snapshot(server_ip)
                write_snapshot(output / "environment_after.json", after)
                (output / "wlan_events.txt").write_text(
                    wlan_events((time.time() - session_started + 120) * 1000), encoding="utf-8")
        except KeyboardInterrupt:
            print("Snapshots skipped.", flush=True)
        summary = summarize(output)
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Saved: {output.resolve()}", flush=True)
    return output
