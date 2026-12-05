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
    def test_stream_reconnects_after_a_dropped_connection(self):
        import socket
        from wireless_rtc.network.payload_sweep import run_stream
        from wireless_rtc.protocol.messages import receive_message, send_message
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        accepted = []

        def serve_one(conn, drop_after):
            rfile, wfile = conn.makefile("rb"), conn.makefile("wb")
            try:
                for count in range(10**6):
                    request = receive_message(rfile)
                    if drop_after is not None and count >= drop_after:
                        conn.close()  # simulate a broken tunnel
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
                # The very first connection breaks after 10 requests; all others are healthy.
                threading.Thread(target=serve_one, args=(conn, 10 if len(accepted) == 1 else None),
                                 daemon=True).start()

        threading.Thread(target=accept_loop, daemon=True).start()
        rows = []
        try:
            result = run_stream("127.0.0.1", [port, port], 1.5, 20, 1024, 1230, 2, None, rows.append)
        finally:
            listener.close()
        self.assertGreaterEqual(result["reconnects"][0], 1)
        late = [r for r in rows if r["connection"] == 0 and int(r["seq"]) > 60]
        self.assertTrue(late and all(r["status"] == "ok" for r in late))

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
            self.assertEqual(summary["stream"]["errors"], 0)
            with (out / "stream.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), 15)
            self.assertEqual({r["connection"] for r in rows}, {"0", "1"})
            self.assertEqual(json.loads((out / "manifest.json").read_text(encoding="utf-8"))["status"], "completed")


if __name__ == "__main__":
    unittest.main()
