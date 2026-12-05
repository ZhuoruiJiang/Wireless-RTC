import shutil
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

from wireless_rtc.network import packet_trace as pt
from wireless_rtc.network.packet_trace_analysis import analyze_phase, merge_direction, _bursts


def free_udp_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class WireFormatTest(unittest.TestCase):
    def test_roundtrip(self):
        data = pt.pack(7, 3, pt.KIND_DATA, 2, 5, 99, 123456789, 1133)
        self.assertEqual(len(data), 1133)
        self.assertEqual(pt.unpack(data), (7, 3, pt.KIND_DATA, 2, 5, 99, 123456789))
        self.assertIsNone(pt.unpack(b"nope" + data[4:]))

    def test_schedule_is_time_ordered_and_complete(self):
        events = list(pt.schedule(pt.ALL_FLOWS, 0.2))
        times = [t for t, _, _ in events]
        self.assertEqual(times, sorted(times))
        counts = {}
        for _, flow, _ in events:
            counts[flow.name] = counts.get(flow.name, 0) + 1
        self.assertEqual(counts, {"up_small": 40, "down_small": 40, "up_request": 5, "down_reply": 5})


class AnalysisTest(unittest.TestCase):
    def test_merge_marks_lost_packets(self):
        sends = [dict(flow="1", seq=str(i), fragment="0", send_ns=str(i * 5_000_000), recv_ns="") for i in range(4)]
        arrivals = [dict(flow="1", seq=str(i), fragment="0", send_ns=str(i * 5_000_000),
                         recv_ns=str(i * 5_000_000 + 12_000_000)) for i in (0, 1, 3)]
        rows = merge_direction(sends, arrivals)
        self.assertEqual([r["recv_ns"] is None for r in rows], [False, False, True, False])

    def test_bursts(self):
        self.assertEqual(_bursts([0, 1, 1, 0, 1, 0, 0, 1]), [2, 1, 1])


class LoopbackSessionTest(unittest.TestCase):
    def test_client_and_server_record_every_packet(self):
        root = Path(tempfile.mkdtemp())
        try:
            port = free_udp_port()
            server = pt.TraceServer(port, root / "server", host="127.0.0.1")
            threading.Thread(target=server.serve_forever, daemon=True).start()
            session = pt.run_client(("127.0.0.1", port), pt.ALL_FLOWS, 1.0, root / "phase")
            time.sleep(1.5)   # server flushes its logs every second
            folder = root / "server" / f"{session:08x}"
            for name in ("server_arrivals.csv", "server_sends.csv"):
                shutil.copy(folder / name, root / "phase" / name)
            server.close()
            result = analyze_phase(root / "phase")
            self.assertNotIn("warning", result)
            for name in ("up_small", "down_small", "up_request", "down_reply"):
                flow = result["flows"][name]
                self.assertGreater(flow["sent"], 0, name)
                self.assertEqual(flow["datagram_loss_pct"], 0.0, name)
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
