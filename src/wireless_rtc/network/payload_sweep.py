"""One-session Wi-Fi measurement: payload sizes plus a 20 ms request stream.

Phase "sizes": serial echo probes whose request and response sizes emulate the
policy traffic of interest (Kinetix state/JSON, pi0.5 with compressed or raw camera
images). Conditions are interleaved in rounds, with the order rotated every
round, so every size sees the same changing radio conditions.

Phase "stream": a request every `period_ms`, alternating over independent TCP
connections (one SSH tunnel process each), without waiting for responses. It
measures whether two requests sent 20-40 ms apart are slow together (link
outage) or independently (per-request event): the open question behind the
trace-replay delay mappings.

Phase "cadence": Kinetix-sized serial requests at different request rates (e.g.
every 20, 100 and 500 ms) in alternating blocks. Tests whether slow responses
depend on how often the robot asks (radio power saving, per-packet loss), which
decides whether requesting more often costs anything.

All phases log Windows Wi-Fi telemetry per request, the cumulative TCP
retransmission and interface byte counters every few seconds, and ICMP echoes to
the first answering router on the path to the server (just behind the Wi-Fi hop)
and to the server itself if it answers. Environment snapshots (power plan, adapter
settings, cached BSSID list, route) are taken before and after, outside the
measurement, and the WLAN event log (connects, roams) is saved at the end. The server only needs the probe
operation (`serve` without a checkpoint), but must be a version that supports
`response_bytes` and serves connections concurrently.
"""
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
import platform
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

SIZE_FIELDS = ["round", "condition", "index_in_round", "request_bytes", "response_bytes",
               "request_start_monotonic_ns", "request_end_monotonic_ns", "wall_time_ns",
               "status", "actual_ms", "server_ms", "error"] + WIFI_FIELDS + ["wifi_age_ms"]
CADENCE_FIELDS = ["block", "period_ms"] + [f for f in SIZE_FIELDS if f not in ("round", "condition", "index_in_round")]
STREAM_FIELDS = ["seq", "connection", "outstanding_on_connection", "send_monotonic_ns", "send_perf_ns",
                 "recv_perf_ns", "status", "actual_ms", "error"] + WIFI_FIELDS + ["wifi_age_ms"]
THRESHOLDS_MS = (80, 160)


def _wire_size(message):
    return len(json.dumps(message, allow_nan=False).encode("utf-8")) + 1


def probe_fields(request_bytes, response_bytes, request_id=0):
    """Probe fields whose full request message is `request_bytes` long (if possible)."""
    base = dict(request_id=request_id, operation="probe", payload="", hold_ms=0,
                response_bytes=0)
    # The server adds request_id/status/server_ms around the payload (~70 bytes).
    response_payload = max(0, response_bytes - 72)
    base["response_bytes"] = response_payload
    payload = max(0, request_bytes - _wire_size(base))
    return dict(payload=incompressible_text(payload), hold_ms=0, response_bytes=response_payload)


class RetransmissionSampler:
    """Cumulative Windows TCPv4 segment counters and all-interface byte counters every
    `interval_s` (raw performance counters: locale independent, no admin rights)."""

    COMMAND = ["powershell", "-NoProfile", "-Command",
               "$c=Get-CimInstance Win32_PerfRawData_Tcpip_TCPv4; "
               "$n=Get-CimInstance Win32_PerfRawData_Tcpip_NetworkInterface | "
               "Measure-Object -Property BytesReceivedPersec,BytesSentPersec -Sum; "
               "\"$($c.SegmentsSentPersec) $($c.SegmentsRetransmittedPersec) $($n[0].Sum) $($n[1].Sum)\""]
    FIELDS = ["monotonic_ns", "wall_time_ns", "segments_sent", "segments_retransmitted",
              "interface_bytes_received", "interface_bytes_sent", "error"]

    def __init__(self, path, interval_s=5):
        self.path, self.interval_s = path, interval_s
        self.enabled = platform.system() == "Windows"
        self.stop = threading.Event()

    def _poll(self):
        row = dict(monotonic_ns=time.monotonic_ns(), wall_time_ns=time.time_ns(), error="")
        try:
            out = subprocess.run(self.COMMAND, capture_output=True, text=True, timeout=10,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.split()
            row.update(segments_sent=int(out[0]), segments_retransmitted=int(out[1]),
                       interface_bytes_received=int(float(out[2])), interface_bytes_sent=int(float(out[3])))
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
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
            self.thread = threading.Thread(target=self._run, name="tcp-retransmissions", daemon=True)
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


class _SerialProber:
    """One request at a time on one connection; reconnects after any failure."""

    def __init__(self, host, port, timeout, telemetry):
        self.host, self.port, self.timeout, self.telemetry = host, port, timeout, telemetry
        self.client = RPCClient(host, port, timeout)

    def warm(self, fields, count):
        for _ in range(count):
            self.client.request("probe", **fields)

    def probe(self, fields):
        """Return a row with timings; never raises for network errors."""
        row = dict(request_bytes=None, response_bytes=None, wall_time_ns=time.time_ns(), error="")
        if self.telemetry is not None:
            row.update(self.telemetry.snapshot())
        row["request_start_monotonic_ns"] = time.monotonic_ns()
        row["start_perf_ns"] = time.perf_counter_ns()
        try:
            if self.client is None:
                self.client = RPCClient(self.host, self.port, self.timeout)
            row["request_bytes"] = _wire_size(dict(request_id=self.client.counter, operation="probe", **fields))
            response, elapsed = self.client.request("probe", **fields)
            row.update(status="ok", actual_ms=elapsed, server_ms=response.get("server_ms"),
                       response_bytes=_wire_size(response))
        except (OSError, EOFError, ValueError) as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
            if self.client is not None:
                self.client.close()
                self.client = None  # never reuse a timed-out stream
        row["request_end_monotonic_ns"] = time.monotonic_ns()
        return row

    def close(self):
        if self.client is not None:
            self.client.close()


def run_sizes(host, port, conditions, duration_s, period_ms, per_round, timeout, telemetry, writer, warmup=3):
    prober = _SerialProber(host, port, timeout, telemetry)
    try:
        for condition in conditions:  # warm up every size before the clock starts
            prober.warm(probe_fields(condition["request_bytes"], condition["response_bytes"]), warmup)
        started = time.perf_counter_ns()
        next_start = started
        round_index = 0
        while time.perf_counter_ns() - started < duration_s * 1e9:
            shift = round_index % len(conditions)
            for condition in conditions[shift:] + conditions[:shift]:
                fields = probe_fields(condition["request_bytes"], condition["response_bytes"])
                for index in range(per_round):
                    _sleep_until(next_start)
                    row = prober.probe(fields)
                    start_perf = row.pop("start_perf_ns")
                    writer(dict(round=round_index, condition=condition["name"], index_in_round=index, **row))
                    # Start-to-start period; a slow response delays only the next start.
                    next_start = max(start_perf + period_ms * 1e6, time.perf_counter_ns())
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
        block = 0
        while time.perf_counter_ns() - started < duration_s * 1e9:
            period_ms = cadence["periods_ms"][block % len(cadence["periods_ms"])]
            block_end = time.perf_counter_ns() + cadence["block_s"] * 1e9
            next_start = time.perf_counter_ns()
            while time.perf_counter_ns() < block_end:
                _sleep_until(next_start)
                row = prober.probe(fields)
                start_perf = row.pop("start_perf_ns")
                writer(dict(block=block, period_ms=period_ms, **row))
                next_start = max(start_perf + period_ms * 1e6, time.perf_counter_ns())
            block += 1
            print(f"  cadence: block {block} ({period_ms} ms) done ({(time.perf_counter_ns()-started)/1e9:.0f}/{duration_s:.0f} s)",
                  flush=True)
    finally:
        prober.close()


def run_stream(host, ports, duration_s, period_ms, request_bytes, response_bytes, timeout, telemetry, writer):
    """Send every `period_ms`, alternating over independent connections, without waiting.

    Reads block without a timeout, so a long outage does not end the phase; a broken
    connection is retried at most once per second and its unanswered requests are
    recorded as errors."""
    fields = probe_fields(request_bytes, response_bytes)
    rows, rows_lock = {}, threading.Lock()

    def reader(conn):
        try:
            while True:
                response = receive_message(conn["rfile"])
                now = time.perf_counter_ns()
                with conn["lock"]:
                    conn["pending"].pop(response.get("request_id"), None)
                with rows_lock:
                    row = rows.get(response.get("request_id"))
                    if row is not None and row["status"] == "pending":
                        ok = response.get("status") == "ok"
                        row.update(recv_perf_ns=now, status="ok" if ok else "error",
                                   actual_ms=(now - row["send_perf_ns"]) / 1e6 if ok else None,
                                   error="" if ok else response.get("error", "server error"))
        except (OSError, EOFError, ValueError) as exc:
            conn["failed"] = f"{type(exc).__name__}: {exc}"

    def connect(port):
        conn = dict(port=port, pending={}, lock=threading.Lock(), failed=None, attempted=time.perf_counter_ns())
        try:
            sock = socket.create_connection((host, port), timeout=min(timeout, 3))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(None)
            conn.update(sock=sock, rfile=sock.makefile("rb"), wfile=sock.makefile("wb"))
            threading.Thread(target=reader, args=(conn,), daemon=True).start()
        except OSError as exc:
            conn.update(sock=None, failed=f"connect: {type(exc).__name__}: {exc}")
        return conn

    connections = [connect(port) for port in ports]
    if any(c["failed"] for c in connections):
        raise OSError(f"Stream connections failed: {[c['failed'] for c in connections]}")
    for conn in connections:  # one warm-up exchange per connection
        send_message(conn["wfile"], dict(request_id=-1, operation="probe", **fields))
    time.sleep(1)
    started = time.perf_counter_ns()
    seq = 0
    reconnects = [0] * len(connections)

    def _stream_loop():
        nonlocal seq
        while time.perf_counter_ns() - started < duration_s * 1e9:
            _sleep_until(started + seq * period_ms * 1e6)
            index = seq % len(connections)
            conn = connections[index]
            if conn["failed"] and time.perf_counter_ns() - conn["attempted"] > 1e9:
                _close(conn)
                conn = connections[index] = connect(conn["port"])
                reconnects[index] += 1
            row = dict(seq=seq, connection=index, status="pending", recv_perf_ns=None, actual_ms=None, error="")
            if telemetry is not None:
                row.update(telemetry.snapshot())
            with conn["lock"]:
                row["outstanding_on_connection"] = len(conn["pending"])
            row["send_monotonic_ns"] = time.monotonic_ns()
            row["send_perf_ns"] = time.perf_counter_ns()
            if conn["failed"]:
                row.update(status="error", error=conn["failed"])
                with rows_lock:
                    rows[seq] = row
            else:
                with rows_lock:
                    rows[seq] = row
                with conn["lock"]:
                    conn["pending"][seq] = row["send_perf_ns"]
                try:
                    send_message(conn["wfile"], dict(request_id=seq, operation="probe", **fields))
                except OSError as exc:
                    conn["failed"] = f"{type(exc).__name__}: {exc}"
            seq += 1
            if seq % 1500 == 0:
                print(f"  stream: {seq} requests sent ({(time.perf_counter_ns()-started)/1e9:.0f}/{duration_s:.0f} s)",
                      flush=True)

    def _close(conn):
        if conn.get("sock") is not None:
            try:
                conn["sock"].shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn["sock"].close()

    def _finish():
        drain_until = time.perf_counter_ns() + timeout * 1e9
        while time.perf_counter_ns() < drain_until and any(c["pending"] for c in connections if not c["failed"]):
            time.sleep(0.05)
        for conn in connections:
            _close(conn)
        with rows_lock:
            for row in rows.values():
                if row["status"] == "pending":
                    row.update(status="error", error="no response (connection lost or drain timeout)")
                writer(row)

    try:
        _stream_loop()
    finally:
        _finish()
    return dict(reconnects=reconnects)


def _quantiles(values):
    if not values:
        return {}
    return dict(n=len(values), p50_ms=quantile(values, .5), p90_ms=quantile(values, .9),
                p95_ms=quantile(values, .95), p99_ms=quantile(values, .99), max_ms=max(values),
                **{f"over_{t}ms_pct": 100 * sum(v > t for v in values) / len(values) for t in THRESHOLDS_MS})


def _read(path):
    return list(csv.DictReader(path.open(newline="", encoding="utf-8"))) if path.exists() else None


def summarize(output):
    output = Path(output)
    summary = {}
    rows = _read(output / "sizes.csv")
    if rows:
        by_condition = {}
        for row in rows:
            by_condition.setdefault(row["condition"], []).append(row)
        summary["sizes"] = {
            name: dict(errors=sum(r["status"] != "ok" for r in items),
                       mean_request_bytes=statistics.mean(int(r["request_bytes"]) for r in items if r["request_bytes"]),
                       **_quantiles([float(r["actual_ms"]) for r in items if r["status"] == "ok"]))
            for name, items in by_condition.items()}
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
        rtt = [float(r["actual_ms"]) if r["status"] == "ok" else math.inf for r in rows]
        unqueued = [int(r["outstanding_on_connection"] or 0) == 0 for r in rows]
        stream = dict(**_quantiles([v for v in rtt if v < math.inf]), errors=sum(v == math.inf for v in rtt),
                      queued_sends=sum(not u for u in unqueued))
        for t in THRESHOLDS_MS:
            slow = [v > t for v in rtt]
            stream[f"p_slow_{t}ms_pct"] = 100 * sum(slow) / len(slow)
            # lag 1: the request sent one period earlier on the OTHER connection (the key
            # independence test); lag 2: the previous request on the SAME connection
            # (inflated by head-of-line blocking). "_unqueued": both sent onto idle connections.
            for lag in (1, 2):
                after = [slow[i] for i in range(lag, len(slow)) if slow[i - lag]]
                clean = [slow[i] for i in range(lag, len(slow)) if slow[i - lag] and unqueued[i] and unqueued[i - lag]]
                stream[f"p_slow_{t}ms_given_lag{lag}_slow_pct"] = 100 * sum(after) / len(after) if after else None
                stream[f"p_slow_{t}ms_given_lag{lag}_slow_unqueued_pct"] = 100 * sum(clean) / len(clean) if clean else None
        summary["stream"] = stream
    pings = {}
    for path in sorted(output.glob("ping_*.csv")):
        prow = _read(path)
        ok = [float(r["rtt_ms"]) for r in prow if r["status"] == "ok"]
        entry = dict(sent=len(prow), lost=len(prow) - len(ok), **_quantiles(ok))
        if stream_rows and ok:
            # Is the link slow too when a stream request is slow? Compare the ping RTT
            # around slow stream sends with the ping RTT overall.
            sends = [(int(r["send_perf_ns"]), float(r["actual_ms"]) if r["status"] == "ok" else math.inf)
                     for r in stream_rows if r.get("send_perf_ns")]
            ping_by_time = sorted((int(r["send_perf_ns"]), float(r["rtt_ms"]) if r["status"] == "ok" else math.inf)
                                  for r in prow)
            import bisect
            times = [t for t, _ in ping_by_time]
            def near(t, window_ns=150e6):
                lo, hi = bisect.bisect_left(times, t - window_ns), bisect.bisect_right(times, t + window_ns)
                return max((v for _, v in ping_by_time[lo:hi]), default=None)
            slow_near = [near(t) for t, v in sends if v > 80]
            all_near = [near(t) for t, v in sends[::10]]
            frac = lambda xs: 100 * sum(x is not None and x > 50 for x in xs) / max(1, sum(x is not None for x in xs))
            entry.update(p_ping_over_50ms_near_any_stream_send_pct=frac(all_near),
                         p_ping_over_50ms_near_slow_stream_send_pct=frac(slow_near),
                         slow_stream_sends=len(slow_near))
        pings[path.stem.replace("ping_", "")] = entry
    if pings:
        summary["ping"] = pings
    rows = [r for r in (_read(output / "retransmissions.csv") or []) if r.get("segments_sent")]
    if len(rows) >= 2:
        sent = int(rows[-1]["segments_sent"]) - int(rows[0]["segments_sent"])
        retrans = int(rows[-1]["segments_retransmitted"]) - int(rows[0]["segments_retransmitted"])
        summary["tcp_retransmissions"] = dict(segments_sent=sent, segments_retransmitted=retrans,
                                              retransmitted_pct=100 * retrans / sent if sent else None,
                                              note="Whole machine, all TCP traffic during the session")
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_payload_sweep(host, port, output, plan, *, phases=("sizes", "cadence", "stream"), stream_ports=None,
                      sizes_duration_s=360, cadence_duration_s=120, stream_duration_s=360, timeout=10,
                      wifi=True, wifi_interface=None, wifi_interval_ms=500, ssh_host=None, ping=True,
                      ping_interval_ms=100, snapshots=True, notes="", run_metadata=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    stream_ports = stream_ports or [port, port + 1]
    server_ip = resolve_ipv4(ssh_host) if ssh_host else None
    manifest = dict(kind="payload_sweep", status="running", host=host, port=port, stream_ports=stream_ports,
                    ssh_host=ssh_host, ssh_host_ip=server_ip, plan=plan, phases=list(phases),
                    sizes_duration_s=sizes_duration_s, cadence_duration_s=cadence_duration_s,
                    stream_duration_s=stream_duration_s, timeout=timeout, notes=notes,
                    platform=platform.platform(), wifi=dict(enabled=wifi, interface=wifi_interface,
                                                            interval_ms=wifi_interval_ms),
                    note=("Echo probes with random (incompressible) payloads emulate traffic sizes; no policy "
                          "inference. Stream requests alternate over independent connections (one SSH "
                          "process per port)."),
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
        with (sampler if sampler is not None else nullcontext()) as telemetry, \
                RetransmissionSampler(output / "retransmissions.csv"):
            for pinger in pingers:
                pinger.__enter__()
            try:
                for phase in phases:
                    manifest.setdefault("phase_start_wall_time_ns", {})[phase] = time.time_ns()
                    save()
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
                        print(f"Phase cadence: periods {c['periods_ms']} ms, {cadence_duration_s:.0f} s", flush=True)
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
                            manifest["stream_result"] = run_stream(
                                host, stream_ports, stream_duration_s, s["period_ms"], s["request_bytes"],
                                s["response_bytes"], timeout, telemetry, w.writerow)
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
        if snapshots:
            print("Snapshot after measurement...", flush=True)
            after = environment_snapshot()
            after["route_to_server"] = route_snapshot(server_ip)
            write_snapshot(output / "environment_after.json", after)
            (output / "wlan_events.txt").write_text(
                wlan_events((time.time() - session_started + 120) * 1000), encoding="utf-8")
        summary = summarize(output)
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Saved: {output.resolve()}", flush=True)
    return output
