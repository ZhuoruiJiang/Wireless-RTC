"""Check the simulator against the live QUIC probe of a packet-trace phase B.

Phase B recorded the 5 ms probes (the link) and, on the same link at the same
time, live QUIC OR and FIS probes (5.6 KB request every 40 ms, 10 ms server hold,
1.2 KB reply). Here the same probe workload runs in the simulator over the trace
of those probes, starting at the trace time where the live requests started, and
the per-mode outcomes are compared with what the live probe recorded.

SIMULATED; the live columns are real measurements.
"""
import csv
import json
from pathlib import Path

from wireless_rtc.isr.sim_endpoints import SimEndpoints
from wireless_rtc.isr.trace_link import TraceLink

REQUEST_BYTES, REPLY_BYTES = 5664, 1230


def live_start_offset_ms(run_dir):
    """Trace time (ms after the first 5 ms probe) of the first live QUIC request."""
    run_dir = Path(run_dir)
    with open(run_dir / "phase_b" / "client_sends.csv", newline="") as f:
        first_probe = next(int(r["send_ns"]) for r in csv.DictReader(f) if r["flow"] == "1")
    with open(run_dir / "phase_b" / "quic_client.csv", newline="") as f:
        first_req = min(int(r["wall_ns"]) for r in csv.DictReader(f) if r["event"] == "sent")
    return (first_req - first_probe) / 1e6


def outcome(requests, horizon_ms=160.0):
    """Comparable numbers from a list of (state, latency_ms or None, adopted)."""
    lat = sorted(l for s, l, a in requests if a and l is not None)
    q = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))] if lat else None
    states = {}
    for s, _, _ in requests:
        states[s] = states.get(s, 0) + 1
    return dict(requests=len(requests), states=states, adopted=len(lat),
                adopted_within_160ms=sum(1 for l in lat if l <= horizon_ms),
                adopted_later_than_1s=sum(1 for l in lat if l > 1000),
                adopted_p50_ms=q(.5), adopted_p95_ms=q(.95))


LEGACY_MODE = {"fis": "isr", "is": "isr_a"}   # names used by the probe when the sessions were recorded


def live_outcome(run_dir, mode):
    with open(Path(run_dir) / "phase_b" / "quic_requests.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] in (mode, LEGACY_MODE.get(mode))]
    norm = lambda r: r["state"] + (f":{r['reason']}" if r["reason"] else "")
    return outcome([(norm(r), float(r["latency_ms"]) if r["latency_ms"] else None, r["adopted"] == "1")
                    for r in rows])


def simulate_probe(link, mode, start_ms, duration_s, tick_parity, service_ms=10.0, horizon=8, control_ms=20.0):
    ep = SimEndpoints(link, mode, infer=lambda payload: (None, REPLY_BYTES),
                      on_reply=lambda *a: True, service_ms=service_ms, horizon=horizon, start_ms=start_ms)
    tick = tick_parity
    end = start_ms + duration_s * 1000
    rid = 0
    while start_ms + tick * control_ms < end:
        t = start_ms + tick * control_ms
        ep.advance(t)
        ep.tick(tick)
        rid += 1
        ep.send(rid, tick, None, REQUEST_BYTES)
        tick += 2
    ep.advance(end + 2000)
    reqs = []
    for r in ep.book.requests.values():
        lat = None if r.reply_ms is None else r.reply_ms - r.sent_ms
        reqs.append((r.state + (f":{r.reason}" if r.reason else ""), lat, r.adopted))
    out = outcome(reqs)
    out["transport"] = ep.transport_stats()
    out["counts"] = dict(ep.counts)
    return out


def validate(run_dir, modes=("or", "fis"), duration_s=None):
    run_dir = Path(run_dir)
    link = TraceLink(run_dir / "phase_b")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    duration_s = duration_s or manifest.get("b_duration_s", 300)
    start = live_start_offset_ms(run_dir)
    result = dict(run=str(run_dir), label="SIMULATED vs live (live = real measurement)",
                  trace=link.stats(), live_start_offset_ms=start, modes={})
    for i, mode in enumerate(modes):
        result["modes"][mode] = dict(live=live_outcome(run_dir, mode),
                                     simulated=simulate_probe(link, mode, start, duration_s, i % 2))
    return result


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", help="packet-trace run directories with a phase B")
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--output", help="write the comparison as JSON")
    args = parser.parse_args(argv)
    results = [validate(d, duration_s=args.duration_s) for d in args.run_dirs]
    for r in results:
        print(r["run"])
        for mode, v in r["modes"].items():
            for side in ("live", "simulated"):
                o = v[side]
                print(f"  {mode:4s} {side:9s} requests {o['requests']:5d} adopted {o['adopted']:5d} "
                      f"<=160ms {o['adopted_within_160ms']:5d} >1s {o['adopted_later_than_1s']:4d} "
                      f"p50 {o['adopted_p50_ms'] or float('nan'):7.1f} p95 {o['adopted_p95_ms'] or float('nan'):8.1f}  "
                      f"{o['states']}")
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
