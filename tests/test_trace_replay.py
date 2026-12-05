import unittest

from wireless_rtc.prediction.rolling import make_predictor
from wireless_rtc.trace_replay import (BufferTriggered, FixedInterval, Rescue, TraceNetwork,
                                       episode_offsets, make_scheduler, run_episode, summarize)

H, DT = 8, 20.0


class FakeNetwork:
    """Constant per-request response time list, consumed in order."""

    def __init__(self, rtts):
        self.rtts, self.i = list(rtts), 0

    def send(self, tick):
        rtt = self.rtts[min(self.i, len(self.rtts) - 1)]
        self.i += 1
        return (None, float("inf")) if rtt is None else (tick + -(-rtt // DT), rtt)


def policy(observation, previous, d, end, tick):
    # Chunk values encode the observation tick so switches are traceable.
    return [[float(tick)] for _ in range(H)]


def step(state, action):
    return [state + 1], state + 1, False, False


def replay(rtts, scheduler, steps=40):
    return run_episode(policy, step, [0], 0, [[-1.0]] * H, FakeNetwork(rtts), scheduler,
                       make_predictor(dict(kind="last", initial_ms=20)), DT, steps)


class TraceNetworkTest(unittest.TestCase):
    # Probe-like spacing: each request starts 80 ms after the previous one ends.
    starts = [0., 90., 420., 515.]
    rtts = [10., 250., 15., 12.]

    def test_indexed_consumes_samples_in_order_from_offset(self):
        net = TraceNetwork(self.starts, self.rtts, "indexed", 90., DT)
        self.assertEqual(net.send(0), (13, 250.))
        self.assertEqual(net.send(1), (2, 15.))

    def test_outage_delays_everything_sent_during_a_slow_sample(self):
        net = TraceNetwork(self.starts, self.rtts, "outage", 90., DT)
        # Sample 1 is outstanding from 90 to 340 ms (episode time 0-250 ms).
        self.assertEqual(net.send(0)[0], 13)
        self.assertEqual(net.send(5)[0], 13)
        # After sample 2 starts (episode time 330 ms) the link is fast again.
        arrival, rtt = net.send(17)
        self.assertEqual(rtt, net.base)

    def test_offsets_fit_inside_trace(self):
        offsets = episode_offsets([0., 1000., 10000.], 5, 2000., 3000.)
        self.assertTrue(all(0 <= o < 8000. for o in offsets))


class SchedulerTest(unittest.TestCase):
    def test_fixed_interval_waits_for_response_and_spacing(self):
        s = FixedInterval(4)
        s.reset(H, DT)
        self.assertTrue(s.should_send(0, 8, [], []))
        s.sent(0)
        self.assertFalse(s.should_send(3, 5, [], []))
        self.assertTrue(s.should_send(4, 4, [], []))
        self.assertFalse(s.should_send(4, 4, [dict(sent=2)], []))

    def test_buffer_triggered_requests_earlier_when_tail_is_long(self):
        s = BufferTriggered(4, quantile_level=1.0, margin=1)
        s.reset(H, DT)
        self.assertEqual(s.interval([15.] * 8), 4)          # need 1 -> min(4, 8-1-1)
        self.assertEqual(s.interval([15.] * 7 + [95.]), 2)  # need 5 -> 8-5-1
        self.assertEqual(s.interval([300.]), 1)

    def test_rescue_fires_once_when_outstanding_request_is_old(self):
        s = Rescue(FixedInterval(4), tau=2)
        s.reset(H, DT)
        s.sent(0)
        live = [dict(sent=0)]
        self.assertFalse(s.should_send(1, 7, live, []))
        self.assertTrue(s.should_send(2, 6, live, []))
        self.assertFalse(s.should_send(3, 5, live + [dict(sent=2)], []))

    def test_make_scheduler(self):
        self.assertIsInstance(make_scheduler(dict(kind="rescue", tau=2, base=dict(kind="fixed", s_min=4))), Rescue)


class RunEpisodeTest(unittest.TestCase):
    def test_constant_fast_network_never_starves(self):
        result = replay([15.], make_scheduler(dict(kind="fixed", s_min=4)))
        self.assertEqual(result["fallback_ticks"], 0)
        self.assertEqual(result["mismatched_switches"], 0)

    def test_sustained_delay_above_half_horizon_starves_serial_controller(self):
        result = replay([95.], make_scheduler(dict(kind="fixed", s_min=4)))
        self.assertGreater(result["fallback_ticks"], 0)

    def test_rescue_request_covers_a_single_spike(self):
        rtts = [15., 15., 300.] + [15.] * 50
        serial = replay(rtts, make_scheduler(dict(kind="fixed", s_min=4)))
        rescued = replay(rtts, make_scheduler(dict(kind="rescue", tau=2, base=dict(kind="fixed", s_min=4))))
        self.assertGreater(serial["fallback_ticks"], 0)
        self.assertEqual(rescued["fallback_ticks"], 0)

    def test_response_built_on_a_superseded_chunk_is_discarded(self):
        # Request 0 at tick 0 is slow (arrives tick 4), the rescue at tick 2 is
        # fast (tick 3) and is applied first, so request 0 is inconsistent.
        rtts = [80., 15., 15.]
        result = replay(rtts, make_scheduler(dict(kind="rescue", tau=2, base=dict(kind="fixed", s_min=4))), steps=6)
        self.assertEqual(result["inconsistent"], 1)

    def test_pipelining_survives_delays_that_starve_a_serial_client(self):
        # Every request takes 100 ms (5 ticks): serial needs 5 + 5 > 8 ticks of chunk, so it
        # starves; with requests every tick a fresh chunk arrives every tick.
        serial = replay([100.], make_scheduler(dict(kind="fixed", s_min=1)), steps=60)
        piped = replay([100.], make_scheduler(dict(kind="window", window=8)), steps=60)
        self.assertGreater(serial["fallback_ticks"], 0)
        self.assertEqual(piped["fallback_ticks"], 0)
        self.assertGreater(serial["longest_fallback"], 0)
        self.assertLessEqual(piped["age_max"], 7)

    def test_saved_rows_round_trip_for_resume(self):
        import json, tempfile
        from pathlib import Path
        from wireless_rtc.trace_replay import read_rows, write_csv
        row = dict(task="a", trace="w", mapping="outage", scheduler="s", episode=3, seed=45,
                   trace_offset_ms=12.5, control_ms=20, success=True, steps=70, requests=9, switches=8,
                   mismatched_switches=1, expired=0, inconsistent=1, lost=0, fallback_ticks=2,
                   stale_prefix=0, longest_fallback=2, age_sum=100, age_max=7,
                   jumps_json=json.dumps([0.25]))
        with tempfile.TemporaryDirectory() as directory:
            write_csv(Path(directory) / "episodes.csv", [row])
            (loaded,) = read_rows(directory)
        expected = {k: v for k, v in row.items() if k != "jumps_json"}
        self.assertEqual({k: loaded[k] for k in expected}, expected)
        self.assertEqual(loaded["jumps"], [0.25])

    def test_summary_averages_tasks_equally(self):
        rows = [dict(trace="w", mapping="indexed", scheduler="s", task=t, success=ok, steps=10,
                     fallback_ticks=0, requests=2, switches=2, mismatched_switches=0, expired=0,
                     inconsistent=0, lost=0, jumps=[0.1], control_ms=20)
                for t, ok in [("a", True), ("a", False), ("b", True)]]
        per_task, combined = summarize(rows, ["a", "b"])
        self.assertEqual(len(per_task), 2)
        self.assertAlmostEqual(combined[0]["mean_solve_rate"], 0.75)


if __name__ == "__main__":
    unittest.main()
