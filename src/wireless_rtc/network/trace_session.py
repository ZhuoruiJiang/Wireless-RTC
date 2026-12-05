"""One recording session against the UDP-reachable server (Dallas Linode).

Phase A (default 15 min): packet trace, all flows (5 ms probes both ways and
  5.6 KB / 1.2 KB request/reply bursts every 40 ms). This is the trace that
  drives the simulator.
Phase B (default 5 min): 5 ms probes both ways + live QUIC OR and FIS probes,
  to check the simulator against what QUIC really did on the same link.

Also recorded: Wi-Fi telemetry every 500 ms, TCP/CPU/AC counters every 5 s,
environment snapshots before/after and the WLAN event log (identifiers removed).
Server-side logs are fetched over SSH at the end.
"""
from contextlib import nullcontext
import json
from pathlib import Path
import platform
import shlex
import subprocess
import threading
import time

from wireless_rtc.network import packet_trace as pt
from wireless_rtc.network.host_probes import (environment_snapshot, resolve_ipv4, route_snapshot,
                                              wlan_events, write_snapshot)
from wireless_rtc.network.packet_trace_analysis import analyze_phase
from wireless_rtc.network.wifi import WifiSampler


def _ssh(target, command, timeout=30):
    return subprocess.run(["ssh", "-4", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", target, command],
                          capture_output=True, text=True, timeout=timeout)


def _fetch(target, remote, local):
    result = subprocess.run(["scp", "-4", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                             f"{target}:{remote}", str(local)], capture_output=True, text=True, timeout=300)
    return result.returncode == 0, result.stderr.strip()


def preflight(server, udp_port, quic_port, ssh_target, server_log_root, quic=True):
    """Fail fast (before any measurement) if a piece is missing."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        rtt = pt.hello(sock, (server, udp_port), int.from_bytes(b"PRE\x00", "big"), [], 1, attempts=15)
    finally:
        sock.close()
    print(f"  packet-trace server answers (UDP {udp_port}), RTT {rtt:.1f} ms", flush=True)
    if quic:
        from wireless_rtc.isr.live_quic import check_quic
        hs = check_quic(server, quic_port)
        print(f"  QUIC probe server answers (UDP {quic_port}), handshake {hs:.1f} ms", flush=True)
    result = _ssh(ssh_target, f"test -d {shlex.quote(server_log_root)} && echo ok")
    if result.stdout.strip() != "ok":
        raise RuntimeError(f"Cannot read server logs over SSH ({ssh_target}:{server_log_root}): "
                           f"{result.stderr.strip() or result.stdout.strip()}")
    print(f"  server logs reachable over SSH ({ssh_target})", flush=True)


def _phase_b_probes(server, udp_port, duration_s, folder, session):
    """Entry point of the separate phase-B probe process."""
    try:
        pt.run_client((server, udp_port), pt.SMALL_FLOWS, duration_s, folder, session=session,
                      progress=lambda el, sent, got: print(
                          f"  phase B probes: {el:.0f} s, sent {sent}, received {got}", flush=True))
    except KeyboardInterrupt:
        pass


WARMUP_S = 10
PROBE_LEAD_S = 3


def keep_awake(on):
    """Ask Windows not to sleep while recording (on battery the default idle sleep
    can be 5 minutes). Same mechanism a video player uses; released at the end.
    Closing the lid still sleeps the laptop."""
    if platform.system() != "Windows":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def warm_up(server, udp_port, folder, seconds=WARMUP_S):
    """Probe traffic before a phase. After a quiet period (e.g. the environment
    snapshot) the Wi-Fi adapter delivered packets in ~80 ms clumps for several
    seconds; this traffic wakes it so the phase itself starts in steady state.
    The warm-up packets are kept in their own folder and not analysed."""
    print(f"  warm-up: {seconds} s of probes", flush=True)
    pt.run_client((server, udp_port), pt.SMALL_FLOWS, seconds, folder)


def run_trace_session(server, output, *, udp_port=47000, quic_port=4433, ssh_target=None,
                      server_log_root="/root/trace-logs", phases=("a", "b"), a_duration_s=900,
                      b_duration_s=300, wifi=True, wifi_interface=None, wifi_interval_ms=500,
                      snapshots=True, notes="", run_metadata=None):
    output = Path(output)
    ssh_target = ssh_target or f"root@{server}"
    print("Preflight...", flush=True)
    preflight(server, udp_port, quic_port, ssh_target, server_log_root, quic="b" in phases)
    output.mkdir(parents=True, exist_ok=False)
    server_ip = resolve_ipv4(server)
    manifest = dict(kind="packet_trace_session", status="running", server=server, server_ip=server_ip,
                    udp_port=udp_port, quic_port=quic_port, phases=list(phases),
                    a_duration_s=a_duration_s, b_duration_s=b_duration_s, notes=notes,
                    platform=platform.platform(),
                    flows={f.name: dict(flow_id=f.flow_id, direction=f.direction, period_ms=f.period_ms,
                                        fragments=f.fragments, datagram_bytes=f.datagram_bytes,
                                        offset_ms=f.offset_ms) for f in pt.ALL_FLOWS},
                    wifi=dict(enabled=wifi, interface=wifi_interface, interval_ms=wifi_interval_ms),
                    note=("UDP packet trace with per-packet send/receive times on both sides "
                          "(laptop clock perf_counter-anchored, server NTP). Phase B adds live QUIC "
                          "OR and FIS probes (5.6 KB requests every 40 ms, 10 ms server hold, "
                          "1.2 KB replies)."),
                    started_wall_time_ns=time.time_ns(), sessions={}, **(run_metadata or {}))
    save = lambda: (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save()
    started = time.time()
    keep_awake(True)
    if snapshots:
        print("Snapshot before measurement (about 30 s)...", flush=True)
        before = environment_snapshot()
        before["route_to_server"] = route_snapshot(server_ip)
        write_snapshot(output / "environment_before.json", before)

    from wireless_rtc.network.payload_sweep import CounterSampler
    sampler = WifiSampler(output / "wifi.csv", wifi_interface, wifi_interval_ms) if wifi else None
    stop = threading.Event()

    def progress(label):
        return lambda el, sent, got: print(f"  {label}: {el:.0f} s, sent {sent}, received {got}", flush=True)

    try:
        with (sampler if sampler is not None else nullcontext()), CounterSampler(output / "counters.csv"):
            if "a" in phases:
                warm_up(server, udp_port, output / "warmup" / "phase_a")
                print(f"Phase A: packet trace, all flows, {a_duration_s:.0f} s", flush=True)
                manifest["phase_a_start_wall_time_ns"] = time.time_ns()
                save()
                sid = pt.run_client((server, udp_port), pt.ALL_FLOWS, a_duration_s, output / "phase_a",
                                    progress=progress("phase A"), stop=stop)
                manifest["sessions"]["phase_a"] = f"{sid:08x}"
                save()
            if "b" in phases:
                warm_up(server, udp_port, output / "warmup" / "phase_b")
                print(f"Phase B: 5 ms probes + live QUIC OR and FIS, {b_duration_s:.0f} s", flush=True)
                manifest["phase_b_start_wall_time_ns"] = time.time_ns()
                save()
                from wireless_rtc.isr.live_quic import run_precise, run_probe, summarize_requests
                import multiprocessing
                import os
                # The 5 ms probes run in their own process: pauses of the QUIC event
                # loop (or its garbage collector) must not stall the trace.
                sid_b = int.from_bytes(os.urandom(4), "big")
                manifest["sessions"]["phase_b"] = f"{sid_b:08x}"
                save()
                probes = multiprocessing.get_context("spawn").Process(
                    target=_phase_b_probes, args=(server, udp_port, b_duration_s + PROBE_LEAD_S + 2,
                                                  str(output / "phase_b"), sid_b), daemon=True)
                probes.start()
                time.sleep(PROBE_LEAD_S)   # probe process up and sending before QUIC starts
                manifest["phase_b_quic_start_wall_time_ns"] = time.time_ns()
                try:
                    qsid, books = run_precise(run_probe(server, quic_port, output / "phase_b", b_duration_s,
                                                        modes=("or", "fis")))
                    manifest["sessions"]["phase_b_quic"] = f"{qsid:08x}"
                    manifest["quic_client_summary"] = summarize_requests(books)
                finally:
                    probes.join(timeout=b_duration_s + 30)
                    if probes.is_alive():
                        probes.terminate()
                save()
        manifest["status"] = "completed"
    except BaseException as exc:
        stop.set()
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
                    wlan_events((time.time() - started + 120) * 1000), encoding="utf-8")
        except KeyboardInterrupt:
            print("Snapshots skipped.", flush=True)
        print("Fetching server logs...", flush=True)
        time.sleep(3)
        fetched = {}
        for key, folder in (("phase_a", "phase_a"), ("phase_b", "phase_b")):
            sid = manifest["sessions"].get(key)
            if sid:
                for name in ("server_arrivals.csv", "server_sends.csv"):
                    ok, err = _fetch(ssh_target, f"{server_log_root}/{sid}/{name}", output / folder / name)
                    fetched[f"{key}/{name}"] = ok or err
        qsid = manifest["sessions"].get("phase_b_quic")
        if qsid:
            ok, err = _fetch(ssh_target, f"{server_log_root}/quic_{qsid}.csv", output / "phase_b" / "quic_server.csv")
            fetched["phase_b/quic_server.csv"] = ok or err
        manifest["server_logs_fetched"] = fetched
        save()
        import gzip, shutil
        for qlog in (output / "phase_b" / "qlog").glob("*/*.qlog"):
            with qlog.open("rb") as src, gzip.open(str(qlog) + ".gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
            qlog.unlink()
        summary = {}
        for folder in ("phase_a", "phase_b"):
            if (output / folder / "client_sends.csv").exists():
                summary[folder] = analyze_phase(output / folder)
        if "quic_client_summary" in manifest:
            summary["phase_b_quic"] = manifest["quic_client_summary"]
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print_summary(summary)
        print(f"Saved: {output.resolve()}", flush=True)
        keep_awake(False)
    return output


def print_summary(summary):
    for phase in ("phase_a", "phase_b"):
        s = summary.get(phase)
        if not s:
            continue
        print(f"{phase}:", flush=True)
        if "warning" in s:
            print(f"  WARNING: {s['warning']}")
        for name, f in s["flows"].items():
            ex = f.get("one_way_excess") or {}
            print(f"  {name:11s} sent {f['sent']:6d}  loss {f['datagram_loss_pct']:5.2f}%  "
                  f"longest loss {f['longest_loss_burst_ms']:.0f} ms  "
                  f"one-way excess p50/p99 {ex.get('p50_ms', float('nan')):.1f}/{ex.get('p99_ms', float('nan')):.1f} ms")
        if "silence_both_directions" in s:
            print(f"  silences > 80 ms: {s['silence_both_directions']}")
    q = summary.get("phase_b_quic")
    if q:
        for mode, v in q.items():
            print(f"  QUIC {mode}: {v['requests']} requests, states {v['states']}, adopted p50/p95 "
                  f"{v['adopted_latency_p50_ms']}/{v['adopted_latency_p95_ms']} ms", flush=True)
