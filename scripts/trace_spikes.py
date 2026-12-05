"""Does a measured RTT trace look like "occasional spikes" or "sustained bad periods"?

Reads a probe trace.csv (columns: status, actual_ms, request_start_monotonic_ns) from
`wireless_rtc probe`. Prints spike statistics, then replays the trace through two
controllers at H=8, 20 ms ticks:

  serial  : the current client (one request in flight, next request s_min ticks after
            the previous one was sent, chunk applied on arrival, prefix d_hat from a
            rolling predictor over the last 8 RTTs).
  hedged  : scheduled switches every s ticks. For the switch at tick a the client sends
            a candidate at every tick in [a-W, a-1], each with exact prefix length a-r.
            At tick a it switches to the freshest candidate that has arrived. If none
            has, it keeps the current chunk and switches to the first candidate that
            arrives later (counted as a late, mismatched switch).

The probe sent one request at a time with a pause after each, so it never measured
what requests 20 ms apart experience. Two replay modes bound that unknown:
  indexed : each sent request takes the next trace sample in order (spikes treated as
            per-request events; optimistic for sending many requests).
  outage  : a request sent at time t, while trace sample i (start s_i, RTT L_i) was
            in flight, arrives at max(t + base, s_i + L_i) (spikes treated as link
            outages that delay everything sent during them; pessimistic).

Usage: python -I trace_spikes.py TRACE.csv [--skip 5]
"""
import argparse
import csv
import math
import statistics

H, DT = 8, 20.0
INF = float("inf")


def load(path, skip):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))[skip:]
    starts, rtts, errors = [], [], 0
    for row in rows:
        start = float(row["request_start_monotonic_ns"]) / 1e6
        if row.get("status") == "ok" and row.get("actual_ms"):
            rtt = float(row["actual_ms"])
        else:
            rtt, errors = INF, errors + 1
        starts.append(start)
        rtts.append(rtt)
    t0 = starts[0]
    return [s - t0 for s in starts], rtts, errors


def roaming(path, skip):
    """Relate slow requests to access-point changes (needs probe --wifi columns)."""
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))[skip:]
    if not rows or "wifi_bssid" not in rows[0]:
        print("\nno wifi_bssid column: rerun the probe with --wifi to relate spikes to roaming")
        return
    t0 = float(rows[0]["request_start_monotonic_ns"]) / 1e6
    changes, previous = [], None
    for row in rows:
        bssid = row.get("wifi_bssid") or None
        if bssid and previous and bssid != previous:
            changes.append(float(row["request_start_monotonic_ns"]) / 1e6 - t0)
        previous = bssid or previous
    slow = [(float(r["request_start_monotonic_ns"]) / 1e6 - t0,
             float(r["actual_ms"]) if r.get("status") == "ok" and r.get("actual_ms") else INF) for r in rows]
    slow = [(t, rtt) for t, rtt in slow if rtt > 160]
    near = [rtt for t, rtt in slow if any(abs(t - c) <= 3000 for c in changes)]
    print(f"\nAP changes (BSSID): {len(changes)}; requests >160 ms: {len(slow)}, "
          f"of which within 3 s of an AP change: {len(near)}"
          + (f" (median {statistics.median([r for r in near if r < INF] or [0]):.0f} ms)" if near else ""))
    # Wi-Fi is polled about once a second, so change times are only accurate to ~1 s.


def runs_above(rtts, threshold):
    runs, current = [], 0
    for rtt in rtts:
        if rtt > threshold:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


def describe(starts, rtts, errors):
    n = len(rtts)
    finite = sorted(r for r in rtts if r < INF)
    q = lambda p: finite[min(len(finite) - 1, int(p * len(finite)))]
    duration_s = starts[-1] / 1000
    print(f"requests {n}, errors/timeouts {errors}, duration {duration_s:.0f} s")
    print(f"RTT p50 {q(.5):.1f} ms, p90 {q(.9):.1f}, p95 {q(.95):.1f}, p99 {q(.99):.1f}, max {finite[-1]:.0f}")
    print("\nthreshold  share   runs  isolated  longest-run  P(spike | prev spike)  P(spike | prev <=20ms)")
    for threshold in [80, 140, 160]:
        flags = [r > threshold for r in rtts]
        share = sum(flags) / n
        runs = runs_above(rtts, threshold)
        after_spike = [flags[i] for i in range(1, n) if flags[i - 1]]
        after_good = [flags[i] for i in range(1, n) if rtts[i - 1] <= 20]
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        print(f"> {threshold:>3} ms  {100*share:5.2f}%  {len(runs):5d}  {100*mean([r == 1 for r in runs]):6.1f}%"
              f"  {max(runs, default=0):11d}  {100*mean(after_spike):20.1f}%  {100*mean(after_good):21.2f}%")
    # Are spikes spread out or concentrated in bad periods? Share of >80 ms spikes
    # that fall in the worst 10% of 10-second windows.
    windows = {}
    for start, rtt in zip(starts, rtts):
        w = windows.setdefault(int(start // 10000), [0, 0])
        w[0] += 1
        w[1] += rtt > 80
    counts = sorted((bad for _, bad in windows.values()), reverse=True)
    top = counts[:max(1, len(counts) // 10)]
    total = sum(counts)
    if total:
        print(f"\n>80 ms spikes in the worst 10% of 10 s windows: {100*sum(top)/total:.1f}% "
              f"(an even spread would give ~10%)")


class Network:
    def __init__(self, starts, rtts, mode):
        self.starts, self.rtts, self.mode = starts, rtts, mode
        self.next_index = 0
        finite = sorted(r for r in rtts if r < INF)
        self.base = finite[len(finite) // 10]
        self.cursor = 0

    def arrival_tick(self, tick):
        """Tick at which a request sent at `tick` is usable (None if never)."""
        if self.mode == "indexed":
            rtt = self.rtts[self.next_index % len(self.rtts)]
            self.next_index += 1
            return None if rtt == INF else tick + math.ceil(rtt / DT)
        now = tick * DT
        while self.cursor + 1 < len(self.starts) and self.starts[self.cursor + 1] <= now:
            self.cursor += 1
        i = self.cursor
        end = self.starts[i] + self.rtts[i]
        if end == INF:  # failed request: outage until the next probe started
            end = self.starts[i + 1] if i + 1 < len(self.starts) else INF
        arrival = max(now + self.base, end)
        return None if arrival == INF else math.ceil(arrival / DT)


def predictor(history, kind):
    if not history:
        return 60.0
    xs = sorted(history)
    return xs[len(xs) // 2] if kind == "p50" else xs[min(len(xs) - 1, int(math.ceil(.95 * (len(xs) - 1))))]


def run_serial(net, ticks, s_min, kind):
    origin, pending, next_req, history = 0, None, 0, []
    starve = switches = sends = mismatched = 0
    ages = []
    for t in range(ticks):
        if pending and pending[0] is not None and pending[0] <= t:
            arrive, sent, d_hat = pending
            history = (history + [(arrive - sent) * DT])[-8:]
            if t - sent < H:
                origin, switches = sent, switches + 1
                mismatched += (t - sent) > d_hat
            pending = None
        elif pending and pending[0] is None and t - pending[1] > 2 * H:
            pending = None  # lost request: give up after a while
        if pending is None and t >= next_req:
            d_hat = math.ceil(predictor(history, kind) / DT)
            pending = (net.arrival_tick(t), t, d_hat)
            sends += 1
            next_req = t + s_min
        if t - origin >= H:
            starve += 1
        else:
            ages.append(t - origin)
    return starve, switches, mismatched, sends, ages


def run_retry(net, ticks, s_min, tau, kind="p50"):
    """Serial client plus one deadline-triggered re-request: if the outstanding request
    has not returned after `tau` ticks, send one more request carrying the CURRENT
    observation (on an independent connection). Use whichever response is newest."""
    origin, flights, next_req, history = 0, [], 0, []
    starve = switches = sends = mismatched = 0
    ages = []
    for t in range(ticks):
        for flight in [f for f in flights if f[0] is not None and f[0] <= t]:
            arrive, sent, d_hat = flight
            history = (history + [(arrive - sent) * DT])[-8:]
            if sent > origin and t - sent < H:
                origin, switches = sent, switches + 1
                mismatched += (t - sent) > d_hat
        flights = [f for f in flights if (f[0] is None or f[0] > t) and t - f[1] <= 2 * H]
        # Responses older than the chunk now executing are useless: forget them.
        flights = [f for f in flights if f[1] > origin]
        d_hat = math.ceil(predictor(history, kind) / DT)
        if not flights and t >= next_req:
            flights.append((net.arrival_tick(t), t, d_hat))
            sends += 1
            next_req = t + s_min
        elif len(flights) == 1 and t - flights[0][1] >= tau:
            flights.append((net.arrival_tick(t), t, d_hat))
            sends += 1
        if t - origin >= H:
            starve += 1
        else:
            ages.append(t - origin)
    return starve, switches, mismatched, sends, ages


def run_hedged(net, ticks, s, window):
    origin, last_switch, candidates = 0, 0, []
    starve = switches = sends = late = 0
    ages = []
    for t in range(ticks):
        target = last_switch + s
        if target - window <= t < target:
            candidates.append((net.arrival_tick(t), t))
            sends += 1
        if t >= target:
            ready = [sent for arrive, sent in candidates if arrive is not None and arrive <= t and t - sent < H]
            if ready:
                origin, last_switch, switches = max(ready), t, switches + 1
                late += t > target
                candidates = []
            elif t - origin >= H - 1:
                # Runway gone and nothing arrived: keep asking every tick.
                candidates.append((net.arrival_tick(t), t))
                sends += 1
        if t - origin >= H:
            starve += 1
        else:
            ages.append(t - origin)
    return starve, switches, late, sends, ages


def replay(starts, rtts, mode):
    ticks = int(starts[-1] // DT)
    print(f"\nreplay mode: {mode}  ({ticks} ticks)")
    print("controller            starve%  switches/s  mismatched-or-late%  obs-age(ticks)  requests/s")
    def show(name, result):
        starve, switches, bad, sends, ages = result
        seconds = ticks * DT / 1000
        print(f"{name:<21} {100*starve/ticks:7.2f}  {switches/seconds:10.1f}  {100*bad/max(1,switches):19.1f}"
              f"  {statistics.mean(ages):14.2f}  {sends/seconds:10.1f}")
    for s_min in [1, 2, 4, 6]:
        for kind in ["p50", "p95"]:
            show(f"serial s_min={s_min} {kind}", run_serial(Network(starts, rtts, mode), ticks, s_min, kind))
    for s_min, tau in [(1, 2), (2, 2), (4, 2), (4, 3)]:
        show(f"retry s_min={s_min} tau={tau}", run_retry(Network(starts, rtts, mode), ticks, s_min, tau))
    for s, window in [(4, 2), (4, 4), (5, 3), (6, 2)]:
        show(f"hedged s={s} W={window}", run_hedged(Network(starts, rtts, mode), ticks, s, window))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--skip", type=int, default=5, help="warmup rows to drop")
    args = parser.parse_args()
    starts, rtts, errors = load(args.trace, args.skip)
    describe(starts, rtts, errors)
    roaming(args.trace, args.skip)
    for mode in ["indexed", "outage"]:
        replay(starts, rtts, mode)


if __name__ == "__main__":
    main()
