"""Per-packet link model replayed from a packet-trace phase (docs/packet_trace.md).

The recorded 5 ms probes (flow 1 up, flow 2 down) say, for each direction, when
each probe actually left its sender, whether it arrived and when. A simulated
packet sent at trace time t in a direction takes the fate of the first probe
that actually left at or after t: dropped if that probe was lost (or could not
be sent), otherwise it arrives when that probe arrived. If the recording's sender
was blocked (e.g. the Wi-Fi driver queue was full), a simulated packet sent
during the block also waits for it.

Using actual send times keeps the recorded packet order: the real link is FIFO
(recorded probes: < 0.01 % arrived before an earlier one). Assigning probes to
nominal 5 ms slots instead reordered ~1 % of packets in the hallway trace, which
QUIC reads as loss.

Clocks: laptop and server clocks differ by hundreds of ms and drift. In each
10 s window min(up raw) + min(down raw) is the window's minimum RTT and
(min up raw - min down raw) / 2 the clock offset, assuming equal minimum one-way
delays; the offset is fitted as a straight line through windows with a normal
minimum RTT and subtracted from every probe.

Limitations: probes are 64 B, so size-dependent serialisation is not modelled;
one probe per ~5 ms, so packets close in time share a fate; splitting the minimum
RTT equally between directions is an assumption.
"""
import bisect
import csv
from pathlib import Path

WINDOW_MS = 10_000.0
MAX_DELAY_MS = 10_000.0   # later than this counts as lost (the probe's 10 s horizon)


def _load(path, flow):
    """Sorted list of (send_ms relative to the first probe, raw delay ns or None)."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["flow"] != flow or r["fragment"] != "0":
                continue
            raw = None if (r["note"] or not r["recv_ns"]) else int(r["recv_ns"]) - int(r["send_ns"])
            rows.append((int(r["send_ns"]), raw))
    rows.sort(key=lambda r: r[0])   # equal send times: do not compare None delays
    if not rows:
        return []
    t0 = rows[0][0]
    return [((s - t0) / 1e6, raw) for s, raw in rows]


def _window_minima(rows, n_windows):
    mins = [None] * n_windows
    for t, raw in rows:
        if raw is None:
            continue
        w = min(n_windows - 1, int(t // WINDOW_MS))
        if mins[w] is None or raw < mins[w]:
            mins[w] = raw
    return mins


class TraceLink:
    def __init__(self, phase_dir, rtt_scale=1.0, extra_one_way_ms=0.0, max_outage_ms=None, bad_ms=100.0,
                 sparse=False):
        phase_dir = Path(phase_dir)
        up = _load(phase_dir / "packets_up.csv", "1")
        down = _load(phase_dir / "packets_down.csv", "2")
        if not up or not down:
            raise ValueError(f"No 5 ms probes in {phase_dir}")
        self.duration_ms = min(up[-1][0], down[-1][0])
        n_windows = max(1, int(self.duration_ms // WINDOW_MS) + 1)
        min_up, min_down = _window_minima(up, n_windows), _window_minima(down, n_windows)
        both = [w for w in range(n_windows) if min_up[w] is not None and min_down[w] is not None]
        if not both:
            raise ValueError(f"No window with probes delivered in both directions: {phase_dir}")
        self.base_rtt_ms = {w: (min_up[w] + min_down[w]) / 1e6 for w in both}
        rtts = sorted(self.base_rtt_ms.values())
        normal = rtts[len(rtts) // 2] + 10.0
        points = [((w + 0.5) * WINDOW_MS, (min_up[w] - min_down[w]) / 2) for w in both
                  if self.base_rtt_ms[w] <= normal]
        mx = sum(x for x, _ in points) / len(points)
        my = sum(y for _, y in points) / len(points)
        sxx = sum((x - mx) ** 2 for x, _ in points)
        slope = sum((x - mx) * (y - my) for x, y in points) / sxx if sxx > 0 else 0.0
        self.clock_drift_ppm = slope            # ns of offset per ms of time = ppm
        offset_ns = lambda t_ms: my + slope * (t_ms - mx)
        self.send_ms, self.delays = {}, {}
        for name, rows, sign in (("up", up, -1), ("down", down, 1)):
            sends, delays = [], []
            for t, raw in rows:
                if t > self.duration_ms:
                    break
                sends.append(t)
                if raw is None:
                    delays.append(None)
                    continue
                one_way = (raw + sign * offset_ns(t)) / 1e6
                one_way = max(0.5, one_way * rtt_scale + extra_one_way_ms)
                delays.append(one_way if one_way <= MAX_DELAY_MS else None)
            self.send_ms[name], self.delays[name] = sends, delays
        self.source = str(phase_dir)
        # sparse: a trace of a live session's own datagrams (isr.live_rtc packet_trace), sent
        # only when the method had something to send (gaps of 20-60 ms, longer between
        # episodes), not every 5 ms. Waiting for the next recorded datagram would add the gap
        # as delay; instead a packet takes the fate of the recorded datagram nearest in time.
        self.sparse = sparse
        self.removed_ms = 0.0
        if max_outage_ms is not None:
            self._cap_outages(max_outage_ms, bad_ms)
            self.source += f" (outages capped at {max_outage_ms:g} ms)"

    def _cap_outages(self, cap_ms, bad_ms):
        """Derived trace: every outage (a run of probes, in either direction, all lost or
        delayed more than bad_ms) longer than cap_ms is cut down to cap_ms; time after a
        cut moves earlier. The raw recording is not modified."""
        intervals = []
        for name in ("up", "down"):
            sends, delays = self.send_ms[name], self.delays[name]
            start = None
            for t, d in zip(sends, delays):
                bad = d is None or d > bad_ms
                if bad and start is None:
                    start = t
                elif not bad and start is not None:
                    intervals.append((start, t))
                    start = None
            if start is not None:
                intervals.append((start, sends[-1]))
        intervals.sort()
        merged = []
        for a, b in intervals:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        cuts = [(a + cap_ms, b) for a, b in merged if b - a > cap_ms]   # removed spans
        starts = [a for a, _ in cuts]
        before = [0.0]
        for a, b in cuts:
            before.append(before[-1] + b - a)

        def remap(t):
            """New time of trace time t; inside a removed span: the span's start."""
            i = bisect.bisect_right(starts, t)
            if i and t < cuts[i - 1][1]:
                return cuts[i - 1][0] - before[i - 1]
            return t - before[i]

        for name in ("up", "down"):
            new_sends, new_delays = [], []
            for t, d in zip(self.send_ms[name], self.delays[name]):
                i = bisect.bisect_right(starts, t)
                if i and t < cuts[i - 1][1]:
                    continue                              # sent inside a removed span
                nt = remap(t)
                new_sends.append(nt)
                new_delays.append(None if d is None else max(0.5, remap(t + d) - nt))
            self.send_ms[name], self.delays[name] = new_sends, new_delays
        self.removed_ms = before[-1]
        self.duration_ms -= self.removed_ms

    def fate(self, direction, t_ms):
        """Delay in ms for a packet sent at trace time t_ms, or None if lost.
        Times beyond the trace wrap around."""
        sends, delays = self.send_ms[direction], self.delays[direction]
        t = t_ms % self.duration_ms
        j = bisect.bisect_left(sends, t)
        if self.sparse:
            if j >= len(sends) or (j > 0 and t - sends[j - 1] < sends[j] - t):
                j -= 1
            return delays[j]
        if j >= len(sends):
            j = 0
            wait = self.duration_ms - t + sends[0]
        else:
            wait = sends[j] - t
        return None if delays[j] is None else wait + delays[j]

    def stats(self):
        out = {}
        for name, d in self.delays.items():
            vals = sorted(x for x in d if x is not None)
            q = lambda p: vals[min(len(vals) - 1, int(p * len(vals)))]
            out[name] = dict(probes=len(d), loss_pct=100 * (len(d) - len(vals)) / len(d),
                             p50_ms=q(.5), p99_ms=q(.99), max_ms=vals[-1])
        rtts = sorted(self.base_rtt_ms.values())
        out["base_rtt_ms"] = dict(min=rtts[0], p50=rtts[len(rtts) // 2], max=rtts[-1])
        out["clock_drift_ppm"] = self.clock_drift_ppm
        out["duration_s"] = self.duration_ms / 1000
        return out
