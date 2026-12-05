import csv
import json
from pathlib import Path
import tempfile
import threading
import unittest

from wireless_rtc.network.payload_sweep import _wire_size, probe_fields, run_payload_sweep
from wireless_rtc.network.transport import RPCClient
from wireless_rtc.network.wifi import parse_interfaces
from wireless_rtc.server.service import make_server

CHINESE_NETSH = """
系统上有 1 个接口:

    名称                   : WLAN
    说明            : Intel(R) Wi-Fi 6 AX201 160MHz
    状态                  : 已连接
    SSID                   : eduroam
    AP BSSID               : 08:7b:87:ab:43:ab
    波段                   : 5 GHz
    通道                : 128
    无线电类型             : 802.11ax
    接收速率(Mbps)         : 258
    传输速率 (Mbps)        : 287
    信号                   : 87%
    Rssi                   : -52
"""


class ServerFixture:
    def __enter__(self):
        self.server = make_server("127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self.server.server_address[1]

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


class PayloadSweepTest(unittest.TestCase):
    def _flaky_server(self, drop_first_after):
        """Echo server whose first connection closes after `drop_first_after` requests."""
        import socket
        from wireless_rtc.protocol.messages import receive_message, send_message
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        accepted = []

        def serve_one(conn, drop_after):
            rfile, wfile = conn.makefile("rb"), conn.makefile("wb")
            try:
                for count in range(10**6):
                    request = receive_message(rfile)
                    if drop_after is not None and count >= drop_after:
                        conn.close()
                        return
                    send_message(wfile, dict(request_id=request["request_id"], status="ok", payload=""))
            except (OSError, EOFError, ValueError):
                pass

        def accept_loop():
            while True:
                try:
                    conn, _ = listener.accept()
                except OSError:
                    return
                accepted.append(conn)
                threading.Thread(target=serve_one, args=(conn, drop_first_after if len(accepted) == 1 else None),
                                 daemon=True).start()

        threading.Thread(target=accept_loop, daemon=True).start()
        return listener

    def test_stream_reconnects_after_a_dropped_connection(self):
        from wireless_rtc.network.payload_sweep import run_stream
        listener = self._flaky_server(10)
        rows = []
        try:
            result = run_stream("127.0.0.1", [listener.getsockname()[1]] * 2, 2.0, 20, 1024, 1230, 2, None, rows.append)
        finally:
            listener.close()
        self.assertTrue(any(e["event"] == "lost" for e in result["events"]))
        self.assertGreaterEqual(sum(e["event"] == "connected" for e in result["events"]), 3)
        late = [r for r in rows if r["connection"] == 0 and r["seq"] > 80]
        self.assertTrue(late and all(r["status"] == "ok" for r in late))
        self.assertEqual(len(rows), result["slots"])  # every slot is accounted for exactly once

    def test_dead_tunnel_does_not_slow_the_other_connection(self):
        import socket
        from wireless_rtc.network.payload_sweep import run_stream
        with ServerFixture() as port:
            closed = socket.socket()
            closed.bind(("127.0.0.1", 0))
            dead_port = closed.getsockname()[1]
            closed.close()  # nothing listens: like a tunnel that is down
            rows = []
            with self.assertRaises(OSError):  # refuses to start with a dead tunnel
                run_stream("127.0.0.1", [port, dead_port], 1.0, 20, 1024, 1230, 2, None, rows.append)

    def test_stalled_peer_never_blocks_the_schedule(self):
        import socket
        from wireless_rtc.network.payload_sweep import run_stream
        from wireless_rtc.protocol.messages import receive_message, send_message
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        conns = []

        def accept_loop():
            while True:
                try:
                    conn, _ = listener.accept()
                except OSError:
                    return
                conns.append(conn)
                if len(conns) == 1:
                    def echo(conn=conn):
                        rfile, wfile = conn.makefile("rb"), conn.makefile("wb")
                        try:
                            while True:
                                request = receive_message(rfile)
                                send_message(wfile, dict(request_id=request["request_id"], status="ok", payload=""))
                        except (OSError, EOFError, ValueError):
                            pass
                    threading.Thread(target=echo, daemon=True).start()
                # the second connection is accepted but never read: a stalled tunnel

        threading.Thread(target=accept_loop, daemon=True).start()
        rows = []
        import time
        started = time.perf_counter()
        try:
            run_stream("127.0.0.1", [listener.getsockname()[1]] * 2, 3.0, 20, 65536, 1230, 1, None, rows.append)
        finally:
            listener.close()
            for c in conns:
                c.close()
        self.assertLess(time.perf_counter() - started, 3.0 + 1 + 3)  # duration + drain + slack
        healthy = [r for r in rows if r["connection"] == 0]
        self.assertGreater(sum(r["status"] == "ok" for r in healthy), 0.9 * len(healthy))
        stalled = [r for r in rows if r["connection"] == 1]
        self.assertTrue(any(r["status"] == "skipped_busy" for r in stalled))
        sends = sorted(r["send_perf_ns"] for r in healthy if r.get("send_perf_ns"))
        self.assertGreater(min(b - a for a, b in zip(sends, sends[1:])), 20e6)  # no burst

    def test_preflight_rejects_a_missing_tunnel(self):
        import socket
        from wireless_rtc.network.payload_sweep import preflight
        with ServerFixture() as port:
            preflight("127.0.0.1", [port, port])  # healthy server, two connections
            closed = socket.socket()
            closed.bind(("127.0.0.1", 0))
            dead = closed.getsockname()[1]
            closed.close()
            with self.assertRaises(OSError):
                preflight("127.0.0.1", [port, dead])

    def test_chinese_netsh_output_is_parsed(self):
        result = parse_interfaces(CHINESE_NETSH)
        self.assertEqual(result["wifi_status"], "ok")
        self.assertEqual(result["wifi_rssi_dbm"], -52.0)
        self.assertEqual(result["wifi_tx_mbps"], 287.0)
        self.assertEqual(result["wifi_bssid"], "08:7b:87:ab:43:ab")

    def test_probe_sizes_are_close_to_targets(self):
        with ServerFixture() as port, RPCClient("127.0.0.1", port, 5) as client:
            for request_bytes, response_bytes in [(1024, 1230), (151552, 6400)]:
                fields = probe_fields(request_bytes, response_bytes)
                sent = _wire_size(dict(request_id=client.counter, operation="probe", **fields))
                response, _ = client.request("probe", **fields)
                self.assertLess(abs(sent - request_bytes), 16)
                self.assertLess(abs(_wire_size(response) - response_bytes), 40)

    def test_payloads_do_not_compress(self):
        import zlib
        fields = probe_fields(65536, 6400)
        payload = fields["payload"].encode("ascii")
        self.assertGreater(len(zlib.compress(payload, 9)), 0.7 * len(payload))
        self.assertEqual(json.dumps(fields["payload"]), '"' + fields["payload"] + '"')  # no JSON escaping

    def test_two_connections_are_served_concurrently(self):
        with ServerFixture() as port, RPCClient("127.0.0.1", port, 5) as slow, \
                RPCClient("127.0.0.1", port, 5) as fast:
            done = threading.Event()
            thread = threading.Thread(target=lambda: (slow.request("probe", hold_ms=500), done.set()))
            thread.start()
            _, elapsed = fast.request("probe", payload="x")
            self.assertLess(elapsed, 300)
            self.assertFalse(done.is_set())
            thread.join()

    def test_short_session_writes_both_phases(self):
        plan = dict(period_ms=20, requests_per_condition_per_round=2,
                    conditions=[dict(name="small", request_bytes=1024, response_bytes=1230),
                                dict(name="big", request_bytes=65536, response_bytes=6400)],
                    cadence=dict(request_bytes=2048, response_bytes=1230, periods_ms=[20, 50], block_s=0.2),
                    stream=dict(period_ms=20, request_bytes=2048, response_bytes=1230))
        with ServerFixture() as port, tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            run_payload_sweep("127.0.0.1", port, out, plan, stream_ports=[port, port],
                              sizes_duration_s=0.5, cadence_duration_s=0.5, stream_duration_s=0.5,
                              wifi=False, snapshots=False, ping=False)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(set(summary["sizes"]), {"small", "big"})
            self.assertEqual(set(summary["cadence"]), {"20ms", "50ms"})
            self.assertEqual(summary["stream"]["no_response"], 0)
            self.assertEqual(summary["stream"]["skipped_late"], 0)
            with (out / "stream.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), 15)
            self.assertEqual({r["connection"] for r in rows}, {"0", "1"})
            self.assertEqual(json.loads((out / "manifest.json").read_text(encoding="utf-8"))["status"], "completed")


if __name__ == "__main__":
    unittest.main()
