import csv
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    import aioquic  # noqa: F401
    HAVE_AIOQUIC = True
except ImportError:
    HAVE_AIOQUIC = False


class OutageLink:
    """12.5 ms one way, everything lost during [start, end) of every period."""

    def __init__(self, period_ms=2000.0, start_ms=500.0, end_ms=900.0, one_way_ms=12.5):
        self.period, self.start, self.end, self.one_way = period_ms, start_ms, end_ms, one_way_ms

    def fate(self, direction, t_ms):
        return None if self.start <= t_ms % self.period < self.end else self.one_way


def toy_episode(link, mode, max_steps=150, **kw):
    from wireless_rtc.isr.sim_run import run_episode
    horizon = 8

    def policy(observation, previous, d, end, tick):
        return [[float(tick)]] * horizon

    def step(state, action):
        return [state + 1.0], state + 1, False, state + 1 >= max_steps

    return run_episode(link, mode, policy, step, [0.0], 0, [[0.0]] * horizon, 1000.0, max_steps, **kw)


@unittest.skipUnless(HAVE_AIOQUIC, "aioquic not installed (pip install -e .[isr])")
class RunEpisodeTest(unittest.TestCase):
    def test_clean_link_never_stalls(self):
        from wireless_rtc.isr.sim_quic import PerfectLink
        for mode in ("seq", "or", "is", "fis"):
            r = toy_episode(PerfectLink(12.5), mode)
            self.assertEqual(r["steps"], 150, mode)
            self.assertEqual(r["stall_ticks"], 0, mode)
            self.assertGreater(r["switches"], 30, mode)
            self.assertEqual(r["server_busy"], 0, mode)

    def test_seq_keeps_one_request_in_flight(self):
        from wireless_rtc.isr.sim_quic import PerfectLink
        r_seq = toy_episode(PerfectLink(45.0), "seq")
        r_or = toy_episode(PerfectLink(45.0), "or")
        self.assertLess(r_seq["requests"], r_or["requests"])   # 100 ms round trip > 80 ms interval (s_min 4)

    def test_reply_age_splits_into_its_parts(self):
        from wireless_rtc.isr.sim_quic import PerfectLink
        r = toy_episode(PerfectLink(12.5), "fis")
        adopted = [x for x in r["replies"] if x["outcome"] == "adopted"]
        self.assertGreater(len(adopted), 10)
        for x in adopted:
            parts = sum(x[p] for p in ("upload_ms", "server_wait_ms", "inference_ms", "download_ms", "client_wait_ms"))
            self.assertAlmostEqual(parts, x["age_ms"], places=6)
            self.assertAlmostEqual(x["inference_ms"], 10.0, places=6)
            self.assertGreaterEqual(x["upload_ms"], 12.5 - 1e-6)
        self.assertAlmostEqual(r["reply_age_mean_ms"], sum(x["age_ms"] for x in adopted) / len(adopted))

    def test_warmup_is_network_only_and_excluded_from_statistics(self):
        from wireless_rtc.isr.sim_quic import PerfectLink
        calls = []

        def policy(observation, previous, d, end, tick):
            calls.append(tick)
            return [[float(tick)]] * 8

        def step(state, action):
            return [state + 1.0], state + 1, False, state + 1 >= 100

        from wireless_rtc.isr.sim_run import run_episode
        cold = run_episode(PerfectLink(12.5), "or", policy, step, [0.0], 0, [[0.0]] * 8, 10000.0, 100)
        calls.clear()
        warm = run_episode(PerfectLink(12.5), "or", policy, step, [0.0], 0, [[0.0]] * 8, 10000.0, 100,
                           warmup_ms=5000.0)
        self.assertTrue(all(t >= 0 for t in calls))                 # policy never called for warm-up
        self.assertEqual(warm["requests"], cold["requests"])       # same cadence inside the episode
        self.assertEqual(warm["steps"], 100)
        self.assertTrue(all(r["obs_tick"] >= 0 for r in warm["replies"]))
        self.assertEqual(warm["inferences"], warm["requests"])
        # with history, the first prediction is the measured ~35 ms (2 ticks), not the 60 ms default (3 ticks)
        self.assertEqual(warm["d_errors"][0], cold["d_errors"][0] + 1)

    def test_wasted_inferences_never_negative_with_warmup(self):
        # Regression: warm-up inferences served while advancing to tick 0 were subtracted
        # twice (they were already in the baseline counts), giving -1 on fast links.
        from wireless_rtc.isr.sim_quic import PerfectLink
        for mode in ("seq", "or", "is", "fis"):
            for s_min in (1, 2):
                r = toy_episode(PerfectLink(5.0), mode, s_min=s_min, warmup_ms=1000.0)
                self.assertGreaterEqual(r["wasted_inferences"], 0, (mode, s_min))
                self.assertGreaterEqual(r["inferences"], r["switches"] + r["backup_switches"], (mode, s_min))

    def test_newest_adoption_uses_replies_built_on_older_chunks(self):
        from wireless_rtc.isr.sim_quic import PerfectLink
        newest = toy_episode(PerfectLink(12.5), "or", s_min=1, adopt="newest")
        compatible = toy_episode(PerfectLink(12.5), "or", s_min=1, adopt="compatible")
        self.assertEqual(newest["stall_ticks"], 0)
        self.assertGreater(newest["stale_prefix"], 0)
        self.assertGreater(newest["switches"], compatible["switches"])
        self.assertLess(newest["exec_age_mean_ticks"], compatible["exec_age_mean_ticks"])

    def test_random_loss_link(self):
        from wireless_rtc.isr.sim_quic import PerfectLink
        from wireless_rtc.isr.sim_run import RandomLossLink
        link = RandomLossLink(PerfectLink(12.5), 0.05, 7)
        fates = [link.fate("up", float(i)) for i in range(20000)]
        lost = sum(f is None for f in fates) / len(fates)
        self.assertAlmostEqual(lost, 0.05, delta=0.01)
        again = RandomLossLink(PerfectLink(12.5), 0.05, 7)
        self.assertEqual(fates[:100], [again.fate("up", float(i)) for i in range(100)])   # same seed, same losses
        r = toy_episode(RandomLossLink(PerfectLink(12.5), 0.05, 1), "or", max_steps=300)
        self.assertGreater(r["dropped_up"] + r["dropped_down"], 0)

    def test_outages_stall_and_fis_cancels(self):
        results = {m: toy_episode(OutageLink(), m, max_steps=300) for m in ("or", "fis")}
        for mode, r in results.items():
            self.assertGreater(r["stall_ticks"], 0, mode)
        fis_cancelled = sum(n for k, n in results["fis"]["request_states"].items() if k.startswith("cancelled"))
        or_cancelled = sum(n for k, n in results["or"]["request_states"].items() if k.startswith("cancelled"))
        self.assertGreater(fis_cancelled, 0)
        self.assertEqual(or_cancelled, 0)

    def test_fixed_prediction(self):
        from wireless_rtc.isr.sim_quic import PerfectLink
        r = toy_episode(PerfectLink(12.5), "fis", predictor_spec=dict(fixed_steps=3))
        self.assertTrue(all(e <= 0 for e in r["d_errors"]))   # replies arrive within 2 ticks < 3


@unittest.skipUnless(HAVE_AIOQUIC, "aioquic not installed (pip install -e .[isr])")
class TraceLinkTest(unittest.TestCase):
    def test_fifo_and_loss_from_recorded_probes(self):
        from wireless_rtc.isr.trace_link import TraceLink
        root = Path(tempfile.mkdtemp())
        try:
            # 4 s of probes; uplink probe 100 lost; downlink delayed by 300 ms around 2 s;
            # server clock 500 ms ahead of the laptop
            fields = ["flow", "seq", "fragment", "send_ns", "recv_ns", "excess_ms", "note"]
            for name, flow, sign, offset in (("up", "1", 1, 0.0), ("down", "2", -1, 2.5)):
                with open(root / f"packets_{name}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(fields)
                    for i in range(800):
                        send = int((1e12 + (offset + i * 5) * 1e6) + (0 if name == "up" else 500e6))
                        delay = 12e6 + (300e6 if name == "down" and 380 <= i < 420 else 0)
                        recv = send + delay + sign * 500e6
                        lost = name == "up" and i == 100
                        w.writerow([flow, i, 0, send, "" if lost else int(recv), "", ""])
            link = TraceLink(root)
            self.assertIsNone(link.fate("up", 500.0))
            self.assertAlmostEqual(link.fate("up", 502.0), 3.0 + 12.0, places=3)
            # each direction's time axis starts at its own first probe
            self.assertAlmostEqual(link.fate("down", 1000.0), 12.0, places=3)
            self.assertAlmostEqual(link.fate("down", 1002.5), 2.5 + 12.0, places=3)
            # the clock offset is removed exactly, so delays equal the recorded ones
            self.assertAlmostEqual(link.delays["down"][380], 312.0, places=3)
            self.assertAlmostEqual(link.delays["down"][420], 12.0, places=3)
            self.assertIsNotNone(link.fate("down", 1950.0))
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
