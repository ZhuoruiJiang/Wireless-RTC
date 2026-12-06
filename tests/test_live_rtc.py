"""Loopback tests of the live RTC QUIC client/server with a fake policy (no JAX)."""
import socket
import threading
import time
import unittest

from wireless_rtc.isr.live_quic import run_precise
from wireless_rtc.isr.live_rtc import (AdaptiveWindow, QuicRtcClient, RtcServerProtocol, pack, run_episode,
                                       serve_rtc, unpack_frames, summarize)

H, A = 8, 2


class FakeRegistry:
    """Replies with chunks whose actions equal the observation tick; optional inference delay."""

    def __init__(self, infer_ms=2.0):
        self.infer_ms = infer_ms
        self.calls = 0

    def available_tasks(self):
        return ["fake"]

    def describe(self):
        return dict(available_tasks=["fake"])

    def select_task(self, task):
        return dict(task=task, level_sha256="x", horizon=H)

    def initialize(self, request):
        return dict(actions=[[0.0] * A for _ in range(H)], observation_tick=0, task=request["task"])

    def infer(self, request):
        self.calls += 1
        time.sleep(self.infer_ms / 1000)
        assert len(request["previous_actions"]) == H
        return dict(actions=[[float(request["observation_tick"])] * A for _ in range(H)])

    def active_backend(self):
        return None


def free_udp_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class LoopbackServer:
    def __init__(self, registry, emulator=None):
        self.port = free_udp_port()
        self.thread = threading.Thread(
            target=lambda: run_precise(serve_rtc("127.0.0.1", self.port, registry, emulator)), daemon=True)
        self.thread.start()
        time.sleep(1.0)


def toy_step(state, action):
    return [0.0], state + 1, False, False


class FramingTest(unittest.TestCase):
    def test_round_trip_with_partial_frames(self):
        data = pack(1, 7, -3, {"a": [1.5, 2]}) + pack(3, 8, 4)
        buffer = bytearray(data[:10])
        self.assertEqual(unpack_frames(buffer), [])
        buffer.extend(data[10:])
        frames = unpack_frames(buffer)
        self.assertEqual([(f[0], f[1], f[2], f[4]) for f in frames], [(1, 7, -3, {"a": [1.5, 2]}), (3, 8, 4, None)])
        self.assertEqual(len(buffer), 0)


class AdaptiveWindowTest(unittest.TestCase):
    def test_grows_without_give_ups_and_halves_on_one(self):
        w = AdaptiveWindow()
        for t in range(10, 80, 10):
            w.update(t)
        self.assertEqual(w.window, 8)
        w.give_up()
        w.update(80)
        self.assertEqual(w.window, 4)


class LoopbackEpisodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = FakeRegistry()
        cls.server = LoopbackServer(cls.registry)
        cls.client = QuicRtcClient("127.0.0.1", cls.server.port, ["seq", "fis"])

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def episode(self, method, spec, steps=60):
        self.client.control(spec["mode"], dict(operation="select_task", task="fake"))
        init = self.client.control(spec["mode"], dict(operation="initialize", task="fake", observation=[0.0], seed=1))
        return run_episode(self.client, method, spec, toy_step, [0.0], 0, init["actions"], steps, "fake")

    def test_both_methods_run_without_stalls_on_loopback(self):
        seq, _ = self.episode("seq", dict(mode="seq", s_min=1))
        fis, _ = self.episode("fis", dict(mode="fis", s_min=1, window="adaptive"))
        for result in (seq, fis):
            self.assertEqual(result["stall_ticks"], 0, result)
            self.assertGreater(result["adopted"], 10, result)
        self.assertGreater(fis["mean_window"], 3)

    def test_overlapping_requests_when_replies_take_longer_than_a_tick(self):
        # With 30 ms inference a serial client can send at most every other tick; the
        # freshness-first client keeps sending (the busy server rejects some of them).
        self.registry.infer_ms = 30.0
        try:
            seq, _ = self.episode("seq", dict(mode="seq", s_min=1))
            fis, _ = self.episode("fis", dict(mode="fis", s_min=1, window="adaptive"))
        finally:
            self.registry.infer_ms = 2.0
        self.assertLess(seq["requests"], 40)
        self.assertGreater(fis["requests"], seq["requests"])
        self.assertGreater(fis["busy"], 0)

    def test_compatible_adoption_never_switches_onto_a_stale_prefix(self):
        self.registry.infer_ms = 30.0
        try:
            fis, records = self.episode("fis", dict(mode="fis", s_min=1, window="adaptive", adopt="compatible"))
        finally:
            self.registry.infer_ms = 2.0
        self.assertEqual(fis["stale_prefix"], 0, fis)
        self.assertGreater(fis["adopted"], 5, fis)
        self.assertEqual(fis["stall_ticks"], 0, fis)

    def test_server_prefix_keeps_pipelined_replies_compatible(self):
        # With 30 ms inference several requests overlap; a client-built prefix makes most
        # replies incompatible, the server-held prefix makes them adoptable at once.
        self.registry.infer_ms = 30.0
        try:
            compat, _ = self.episode("fis", dict(mode="fis", s_min=1, window="adaptive", adopt="compatible"))
            sp, records = self.episode("fis", dict(mode="fis", s_min=1, window="adaptive", adopt="compatible",
                                                   server_prefix=True, early_backup=True))
        finally:
            self.registry.infer_ms = 2.0
        self.assertEqual(sp["stale_prefix"], 0, sp)
        backups = sum(r["outcome"] in ("backup", "backup_adopted") for r in records)
        self.assertLess(backups, sp["adopted"], sp)
        self.assertGreaterEqual(sp["adopted"], compat["adopted"], (sp, compat))

    def test_server_drops_requests_from_another_episode(self):
        # Requests of an earlier episode arriving late must not touch the fresh episode.
        spec = dict(mode="fis", s_min=1, window="adaptive", adopt="compatible", server_prefix=True)
        self.client.control("fis", dict(operation="select_task", task="fake"))
        init = self.client.control("fis", dict(operation="initialize", task="fake", observation=[0.0], seed=1,
                                               epoch=5))
        stale, records = run_episode(self.client, "m", spec, toy_step, [0.0], 0, init["actions"], 30, "fake",
                                     epoch=4)
        self.assertEqual(stale["adopted"], 0, stale)
        self.assertTrue(any(str(r["outcome"]) == "server_reset:stale_at_server" for r in records))
        fresh, _ = run_episode(self.client, "m", spec, toy_step, [0.0], 0, init["actions"], 30, "fake", epoch=5)
        self.assertGreater(fresh["adopted"], 5, fresh)

    def test_delayed_older_initialize_does_not_reset_the_episode(self):
        # A retried initialize gets a larger epoch; the first attempt arriving late is ignored.
        spec = dict(mode="fis", s_min=1, window="adaptive", adopt="compatible", server_prefix=True)
        self.client.control("fis", dict(operation="select_task", task="fake"))
        init = self.client.control("fis", dict(operation="initialize", task="fake", observation=[0.0], seed=1,
                                               epoch=10_000_001))
        self.client.control("fis", dict(operation="initialize", task="fake", observation=[0.0], seed=1,
                                        epoch=10_000_000))
        result, _ = run_episode(self.client, "m", spec, toy_step, [0.0], 0, init["actions"], 30, "fake",
                                epoch=10_000_001)
        self.assertGreater(result["adopted"], 5, result)

    def test_summary_ignores_unpaired_and_disconnected_episodes(self):
        rows = [dict(method="seq", task="t", seed=s, success=True, steps=10, stall_ticks=0) for s in range(3)]
        rows += [dict(method="fis", task="t", seed=0, success=True, steps=10, stall_ticks=0),
                 dict(method="fis", task="t", seed=1, success=False, steps=10, stall_ticks=5, connection_lost=True)]
        out = summarize(rows)
        self.assertEqual(out["seq"]["episodes"], 1)
        self.assertEqual(out["excluded_episodes"], 3)

    def test_predictor_ignores_requests_the_method_withdrew(self):
        from wireless_rtc.isr.live_rtc import _predict_steps
        records = {i: dict(outcome="adopted", reply_ms=40.0 + i * 20, sent_ms=i * 20.0) for i in range(4)}
        records.update({i: dict(outcome="cancelled:superseded", reply_ms=None, sent_ms=i * 20.0)
                        for i in range(4, 12)})
        self.assertEqual(_predict_steps(records, list(range(12)), now_ms=1000.0), 2)

    def test_consecutive_episodes_restart_ticks_cleanly(self):
        # FIS's server skips requests not newer than the last one it served; without a
        # per-episode reset the second episode's ticks (restarting at 0) would all be dropped.
        for _ in range(2):
            fis, records = self.episode("fis", dict(mode="fis", s_min=1, window=4), steps=40)
            self.assertEqual(fis["stall_ticks"], 0, fis)
            self.assertFalse(any(str(r["outcome"]).startswith("server_reset") for r in records))

    def test_summary_pairs_episodes_by_task_and_seed(self):
        rows = [dict(method="seq", task="t", seed=s, success=s % 2 == 0, steps=10, stall_ticks=0, requests=5)
                for s in range(6)]
        rows += [dict(method="fis", task="t", seed=s, success=True, steps=10, stall_ticks=0, requests=9)
                 for s in range(6)]
        out = summarize(rows)
        self.assertEqual(out["fis"]["paired_vs_seq"]["only_this"], 3)
        self.assertEqual(out["fis"]["paired_vs_seq"]["only_baseline"], 0)


class RobustnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = LoopbackServer(FakeRegistry())

    def test_control_reconnects_after_the_connection_was_terminated(self):
        client = QuicRtcClient("127.0.0.1", self.server.port, ["seq", "fis"])
        try:
            proto = client.protocols["fis"]
            client.loop.call_soon_threadsafe(proto.close)
            deadline = time.time() + 5
            while client.connected("fis") and time.time() < deadline:
                time.sleep(0.05)
            self.assertFalse(client.connected("fis"))
            client.control("fis", dict(operation="select_task", task="fake"))
            self.assertTrue(client.connected("fis"))
            self.assertEqual(client.reconnects["fis"], 1)
            init = client.control("fis", dict(operation="initialize", task="fake", observation=[0.0], seed=1, epoch=7))
            result, _ = run_episode(client, "m", dict(mode="fis", s_min=1, window="adaptive"), toy_step, [0.0], 0,
                                    init["actions"], 40, "fake", epoch=7)
            self.assertFalse(result["connection_lost"])
            self.assertGreater(result["adopted"], 5)
        finally:
            client.close()

    def test_no_catch_up_ticks_after_an_overrun(self):
        client = QuicRtcClient("127.0.0.1", self.server.port, ["seq"])
        try:
            client.control("seq", dict(operation="select_task", task="fake"))
            init = client.control("seq", dict(operation="initialize", task="fake", observation=[0.0], seed=1, epoch=3))

            def slow_step(state, action):
                if state == 5:
                    time.sleep(0.08)          # one 80 ms hiccup of the control loop
                return [0.0], state + 1, False, False

            started = time.perf_counter()
            result, _ = run_episode(client, "m", dict(mode="seq", s_min=1), slow_step, [0.0], 0, init["actions"],
                                    30, "fake", epoch=3)
            elapsed = time.perf_counter() - started
            self.assertEqual(result["overrun_ticks"], 1)
            # 29 paced ticks after the hiccup's 80 ms; catching up would finish in ~0.6 s
            self.assertGreater(elapsed, 0.64)
        finally:
            client.close()


class SpikyLink:
    """15 ms each way; every 20th datagram in each direction is lost."""

    def __init__(self):
        self.n = {"up": 0, "down": 0}

    def fate(self, direction, t_ms):
        self.n[direction] += 1
        return None if self.n[direction] % 20 == 0 else 15.0


class EmulatedLinkTest(unittest.TestCase):
    def test_episodes_survive_an_emulated_lossy_link(self):
        from wireless_rtc.isr.live_rtc import TraceEmulator
        emulator = TraceEmulator(SpikyLink())
        server = LoopbackServer(FakeRegistry(), emulator)
        client = QuicRtcClient("127.0.0.1", server.port, ["seq", "fis"])
        try:
            for spec in (dict(mode="seq", s_min=1), dict(mode="fis", s_min=1, window="adaptive", adopt="compatible")):
                client.control(spec["mode"], dict(operation="select_task", task="fake"))
                init = client.control(spec["mode"], dict(operation="initialize", task="fake", observation=[0.0],
                                                         seed=1))
                result, _ = run_episode(client, "m", spec, toy_step, [0.0], 0, init["actions"], 80, "fake")
                self.assertGreater(result["adopted"], 5, result)
                self.assertEqual(result["stale_prefix"], 0, result)
            # the session's own datagrams, matched across both ends, form a packet trace
            import tempfile
            from wireless_rtc.isr.live_rtc import fetch_packet_trace
            from wireless_rtc.isr.trace_link import TraceLink
            with tempfile.TemporaryDirectory() as tmp:
                stats = fetch_packet_trace(client, "seq", 0, tmp, page=500, tail_s=0.3)
                for name in ("up", "down"):
                    self.assertGreater(stats[name]["datagrams"], 100, stats)
                    self.assertAlmostEqual(stats[name]["lost_pct"], 5.0, delta=1.5)
                link = TraceLink(tmp)
                delays = [d for d in link.delays["up"] + link.delays["down"] if d is not None]
                self.assertLess(abs(sorted(delays)[len(delays) // 2] - 15.0), 3.0)
        finally:
            client.close()
        self.assertGreater(emulator.counts["up_dropped"], 0)
        self.assertGreater(emulator.counts["down_dropped"], 0)


class LossyDelay:
    """15 ms each way, 5 % of datagrams lost (deterministic)."""

    def __init__(self):
        import random
        self.rng = random.Random(7)

    def fate(self, direction, t_ms):
        return None if self.rng.random() < 0.05 else 15.0


class BackpressureTest(unittest.TestCase):
    def test_lossy_link_holds_requests_instead_of_cancelling_uploads(self):
        # Loss shrinks QUIC's congestion window, so uploads queue at the sender: backpressure
        # waits for the link instead of piling up (or cancelling) half-sent requests.
        from wireless_rtc.isr.live_rtc import TraceEmulator
        server = LoopbackServer(FakeRegistry(), TraceEmulator(LossyDelay()))
        client = QuicRtcClient("127.0.0.1", server.port, ["fis"])
        big = [0.123456] * 1200                              # ~10 KB per request
        spec = dict(mode="fis", s_min=1, window="adaptive", adopt="compatible", server_prefix=True,
                    early_backup=True, cancel_rule="none", backpressure=True)
        try:
            client.control("fis", dict(operation="select_task", task="fake"))
            epoch = client.next_rid()
            init = client.control("fis", dict(operation="initialize", task="fake", observation=[0.0], seed=1,
                                               epoch=epoch))
            result, records = run_episode(client, "m", spec, lambda s, a: (big, s + 1, False, False), big, 0,
                                          init["actions"], 200, "fake", epoch=epoch)
            seen = client.control("fis", dict(operation="request_log", since=0))
        finally:
            client.close()
        self.assertGreater(result["held"], 0, result)
        self.assertFalse(any(str(r["outcome"]).startswith("cancelled:upload") for r in records))
        self.assertGreater(result["adopted"], 5, result)
        answered = [r for r in records if r["outcome"] == "adopted"]
        self.assertGreater(sum(bool(r.get("upload_acked_ms")) for r in answered), len(answered) // 2)
        self.assertGreaterEqual(seen["total"], 0.8 * result["requests"])   # lost uploads never arrive


class ManyEpisodesTest(unittest.TestCase):
    def test_serial_connection_survives_more_than_128_episodes(self):
        # Each serial episode used to leak its shared stream; at 128 the server granted no
        # more streams and the next initialize timed out.
        server = LoopbackServer(FakeRegistry(infer_ms=1.0))
        client = QuicRtcClient("127.0.0.1", server.port, ["seq"])
        try:
            client.control("seq", dict(operation="select_task", task="fake"))
            for _ in range(140):
                client.reset_book("seq")
                epoch = client.next_rid()
                init = client.control("seq", dict(operation="initialize", task="fake", observation=[0.0], seed=1,
                                                   epoch=epoch), timeout=5.0)
                result, _ = run_episode(client, "m", dict(mode="seq", s_min=1), toy_step, [0.0], 0,
                                        init["actions"], 3, "fake", epoch=epoch)
            self.assertGreater(result["requests"], 0)
            self.assertLess(len(client.protocols["seq"]._quic._streams), 20)
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
