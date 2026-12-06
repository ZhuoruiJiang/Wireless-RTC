import threading
import time
import unittest

from wireless_rtc.client.live_or import MedianPredictor, PipeClient
from wireless_rtc.server.pipelined import make_pipelined_server


class SlowPolicy:
    def __init__(self, ms):
        self.ms = ms

    def describe(self):
        return dict(task="t")

    def select_task(self, task):
        return dict(task=task, horizon=8)

    def initialize(self, request):
        return dict(actions=[[0.0]] * 8, observation_tick=0)

    def infer(self, request):
        time.sleep(self.ms / 1000)
        return dict(actions=[[float(request["observation_tick"])]] * 8,
                    observation_tick=request["observation_tick"], inference_ms=self.ms)


class PipelinedServerTest(unittest.TestCase):
    def setUp(self):
        self.server = make_pipelined_server("127.0.0.1", 0, SlowPolicy(60))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = PipeClient("127.0.0.1", self.server.server_address[1])

    def tearDown(self):
        self.client.close()
        self.server.shutdown()
        self.server.server_close()

    def collect(self, n, timeout=2.0):
        out, deadline = [], time.time() + timeout
        while len(out) < n and time.time() < deadline:
            try:
                out.append(self.client.inbox.get(timeout=0.1))
            except Exception:
                pass
        return out

    def test_single_slot_busy_reject_and_pipelining(self):
        ids = [self.client.send("infer", observation_tick=i, episode_key="k") for i in range(4)]
        replies = {m["request_id"]: m for m in self.collect(4)}
        self.assertEqual(set(replies), set(ids))
        self.assertEqual(replies[ids[0]]["status"], "ok")
        self.assertTrue(all(replies[i]["status"] == "busy" for i in ids[1:]))
        # busy replies come back before the running inference finishes
        self.assertLess(replies[ids[1]]["_recv"], replies[ids[0]]["_recv"])
        self.assertTrue(all(m["episode_key"] == "k" for m in replies.values()))

    def test_control_call_waits_for_slot_and_ignores_other_replies(self):
        self.client.send("infer", observation_tick=1, episode_key="old")
        reply = self.client.call("select_task", task="x", timeout=5)
        self.assertEqual(reply["horizon"], 8)
        self.assertEqual(self.client.call("initialize", timeout=5)["observation_tick"], 0)


class QuicServerTest(unittest.TestCase):
    port = 47434

    @classmethod
    def setUpClass(cls):
        import asyncio
        from wireless_rtc.server.quic_policy import serve_quic
        threading.Thread(target=lambda: asyncio.run(serve_quic("127.0.0.1", cls.port, SlowPolicy(60))),
                         daemon=True).start()
        time.sleep(1.0)

    def setUp(self):
        from wireless_rtc.client.live_or import QuicPipeClient
        self.client = QuicPipeClient("127.0.0.1", self.port)

    def tearDown(self):
        self.client.close()

    def collect(self, n, timeout=2.0):
        out, deadline = [], time.time() + timeout
        while len(out) < n and time.time() < deadline:
            try:
                out.append(self.client.inbox.get(timeout=0.1))
            except Exception:
                pass
        return out

    def test_shared_stream_busy_reject(self):
        ids = [self.client.send("infer", observation_tick=i, episode_key="a", shared=True) for i in range(3)]
        replies = {m["request_id"]: m["status"] for m in self.collect(3)}
        self.assertEqual(replies, {ids[0]: "ok", ids[1]: "busy", ids[2]: "busy"})

    def test_fis_server_skips_stale_and_client_cancels(self):
        new = self.client.send("infer", observation_tick=10, episode_key="b", fis=True)
        old = self.client.send("infer", observation_tick=9, episode_key="b", fis=True)
        replies = {m["request_id"]: m["status"] for m in self.collect(2)}
        self.assertEqual(replies, {new: "ok", old: "cancelled"})
        time.sleep(0.1)
        rid = self.client.send("infer", observation_tick=11, episode_key="b", fis=True)
        time.sleep(0.01)
        self.client.cancel([rid])
        self.assertEqual(self.collect(1, timeout=0.5), [])     # cancelled: no reply delivered
        self.assertEqual(self.client.call("select_task", task="x", timeout=5)["horizon"], 8)

    def test_many_cancelled_streams_do_not_exhaust_stream_limit(self):
        for i in range(140):                       # aioquic allows 128 open bidi streams
            rid = self.client.send("infer", observation_tick=1000 + i, episode_key="c", fis=True)
            time.sleep(0.015)                      # accepted: inference running
            self.client.cancel([rid])
            time.sleep(0.06)                       # slot free again
        time.sleep(0.3)
        while not self.client.inbox.empty():
            self.client.inbox.get_nowait()
        rid = self.client.send("infer", observation_tick=5000, episode_key="c", fis=True)
        self.assertIn(rid, [m["request_id"] for m in self.collect(1, timeout=3)])


class PredictorTest(unittest.TestCase):
    def test_rolling_median(self):
        p = MedianPredictor(window=3, initial_ms=60)
        self.assertEqual(p.predict(), 60)
        for x in (10, 20, 30, 1000):
            p.update(x)
        self.assertEqual(p.predict(), 30)


if __name__ == "__main__":
    unittest.main()
