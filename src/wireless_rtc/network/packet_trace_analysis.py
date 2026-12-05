"""Merge both sides of a packet-trace session and summarise loss/delay per direction.

Inputs in a phase folder: client_sends.csv, client_arrivals.csv (laptop) and
server_sends.csv, server_arrivals.csv (fetched from the server). Output:
packets_up.csv / packets_down.csv (one row per sent datagram, with arrival time
and one-way delay excess) and a summary dict.

One-way delay excess = (receive - send) minus the minimum of that quantity over a
+-10 s window in the same direction. It removes the clock offset between laptop
and server and slow drift; what remains is queueing, retries and outages.
"""
import bisect
import csv
from pathlib import Path
import statistics

from wireless_rtc.network.packet_trace import FLOWS_BY_ID, UP, DOWN

WINDOW_NS = 10_000_000_000


def _read(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def merge_direction(sends, arrivals):
    """One row per sent datagram: flow, seq, fragment, send_ns, recv_ns (None if lost)."""
    got = {}
    for r in arrivals:
        key = (int(r["flow"]), int(r["seq"]), int(r["fragment"]))
        got.setdefault(key, int(r["recv_ns"]))  # first copy wins
    rows = []
    for r in sends:
        if r["recv_ns"]:  # sender-side note such as error:... / no_address
            note = r["recv_ns"]
        else:
            note = ""
        key = (int(r["flow"]), int(r["seq"]), int(r["fragment"]))
        rows.append(dict(flow=key[0], seq=key[1], fragment=key[2], send_ns=int(r["send_ns"]),
                         recv_ns=got.get(key), note=note))
    rows.sort(key=lambda x: x["send_ns"])
    return rows


def add_excess(rows):
    raw = [(r["recv_ns"] - r["send_ns"]) if r["recv_ns"] is not None else None for r in rows]
    times = [r["send_ns"] for r in rows]
    # rolling minimum over +-WINDOW using only delivered packets
    delivered = [(t, d) for t, d in zip(times, raw) if d is not None]
    dt = [t for t, _ in delivered]
    for r, t, d in zip(rows, times, raw):
        if d is None:
            r["excess_ms"] = None
            continue
        lo, hi = bisect.bisect_left(dt, t - WINDOW_NS), bisect.bisect_right(dt, t + WINDOW_NS)
        base = min(x for _, x in delivered[lo:hi])
        r["excess_ms"] = (d - base) / 1e6


def write_packets(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["flow", "seq", "fragment", "send_ns", "recv_ns", "excess_ms", "note"])
        for r in rows:
            w.writerow([r["flow"], r["seq"], r["fragment"], r["send_ns"],
                        "" if r["recv_ns"] is None else r["recv_ns"],
                        "" if r["excess_ms"] is None else f"{r['excess_ms']:.3f}", r["note"]])


def _quantiles(values):
    if not values:
        return {}
    v = sorted(values)
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    return dict(n=len(v), p50_ms=q(.5), p90_ms=q(.9), p99_ms=q(.99), max_ms=v[-1],
                over_50ms_pct=100 * sum(x > 50 for x in v) / len(v))


def _bursts(flags):
    out, cur = [], 0
    for f in flags:
        if f:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def _silent_gaps(rows, threshold_ms):
    """Gaps between consecutive arrivals longer than threshold (receiver hears nothing)."""
    arr = sorted(r["recv_ns"] for r in rows if r["recv_ns"] is not None)
    gaps = [(b - a) / 1e6 for a, b in zip(arr, arr[1:])]
    long = [g for g in gaps if g > threshold_ms]
    return dict(count=len(long), longest_ms=max(gaps) if gaps else None,
                p50_ms=statistics.median(long) if long else None)


def summarize_flow(rows, flow):
    sel = [r for r in rows if r["flow"] == flow.flow_id]
    if not sel:
        return dict(sent=0)
    # loss per period (a request is lost if any fragment is lost)
    periods = {}
    for r in sel:
        periods.setdefault(r["seq"], []).append(r)
    period_lost = [any(x["recv_ns"] is None for x in frags) for _, frags in sorted(periods.items())]
    lost = [r["recv_ns"] is None for r in sel]
    bursts = sorted(_bursts(period_lost))
    out = dict(
        direction=flow.direction, period_ms=flow.period_ms, fragments=flow.fragments,
        datagram_bytes=flow.datagram_bytes, sent=len(sel),
        datagram_loss_pct=100 * sum(lost) / len(sel),
        periods=len(periods), period_loss_pct=100 * sum(period_lost) / len(periods),
        loss_bursts=len(bursts), single_period_losses=sum(1 for b in bursts if b == 1),
        longest_loss_burst_periods=bursts[-1] if bursts else 0,
        longest_loss_burst_ms=(bursts[-1] * flow.period_ms) if bursts else 0,
        one_way_excess=_quantiles([r["excess_ms"] for r in sel if r["excess_ms"] is not None]),
        silent_gaps_over_80ms=_silent_gaps(sel, 80),
        sender_errors=sum(1 for r in sel if r["note"]),
    )
    if flow.fragments > 1:
        # time for the whole burst to arrive (last fragment), excess over its window minimum
        complete = [max(x["excess_ms"] for x in frags) for _, frags in periods.items()
                    if all(x["excess_ms"] is not None for x in frags)]
        out["burst_complete_excess"] = _quantiles(complete)
    return out


def _outages(up_rows, down_rows, threshold_ms=80):
    """Intervals where neither small flow delivered anything for > threshold."""
    up = sorted(r["recv_ns"] for r in up_rows if r["flow"] == 1 and r["recv_ns"] is not None)
    down = sorted(r["recv_ns"] for r in down_rows if r["flow"] == 2 and r["recv_ns"] is not None)

    def gaps(arr):
        return [(a, b) for a, b in zip(arr, arr[1:]) if (b - a) / 1e6 > threshold_ms]

    gu, gd = gaps(up), gaps(down)
    both = []
    j = 0
    for a, b in gu:
        for c, d in gd:
            s, e = max(a, c), min(b, d)
            if (e - s) / 1e6 > threshold_ms:
                both.append((e - s) / 1e6)
    return dict(threshold_ms=threshold_ms, uplink_only_gaps=len(gu) - len(both),
                downlink_only_gaps=len(gd) - len(both), both_directions_gaps=len(both),
                both_longest_ms=max(both) if both else None)


def analyze_phase(folder):
    folder = Path(folder)
    up = merge_direction(_read(folder / "client_sends.csv"), _read(folder / "server_arrivals.csv"))
    down = merge_direction(_read(folder / "server_sends.csv"), _read(folder / "client_arrivals.csv"))
    for rows in (up, down):
        if rows:
            add_excess(rows)
    write_packets(folder / "packets_up.csv", up)
    write_packets(folder / "packets_down.csv", down)
    flows = {}
    for flow in FLOWS_BY_ID.values():
        rows = up if flow.direction == UP else down
        if any(r["flow"] == flow.flow_id for r in rows):
            flows[flow.name] = summarize_flow(rows, flow)
    result = dict(flows=flows)
    if up and down:
        result["silence_both_directions"] = _outages(up, down)
    if not _read(folder / "server_arrivals.csv"):
        result["warning"] = "server logs missing: uplink loss and downlink cannot be computed"
    return result
