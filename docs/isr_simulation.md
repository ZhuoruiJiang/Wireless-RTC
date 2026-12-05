# Trace-driven simulation of B0, OR, ISR-A and ISR

All results from this procedure are **SIMULATED** and labelled so in every manifest.
They replay recorded Wi-Fi (docs/packet_trace.md); they are not live rollouts.

## What runs

| Part | Implementation |
|---|---|
| Robot and task | Kinetix physics, 20 ms ticks, chunks of H = 8 (catcher_v3, hard_lunar_lander, mjc_walker) |
| Policy | Real checkpoints (`checkpoints/24/policies`), guided RTC inference on the GPU; the sampling key depends on the episode seed and observation tick only, so every method gets the same sample for the same observation |
| Server | One inference slot, busy rejection, no queue; inference time charged as 10 ms (CPU inference measured on the Dallas server); ISR skips stale requests and resets superseded replies |
| Transport | Two real aioquic 1.9.2 endpoints in logical time (`isr/sim_quic.py`); B0/OR one shared stream, ISR-A/ISR a stream per request; ISR cancels as in `isr/logic.py` |
| Link | Every datagram dropped or delayed as the recorded 5 ms probe of the same direction that left at or after its send time (`isr/trace_link.py`); FIFO per direction, as recorded |
| Client | Requests every s_min = 2 ticks (B0: only with nothing in flight); censored rolling-p50 delay prediction for the guidance prefix (or fixed d = 2 in the ablation) |

Adoption follows the handoff rules: a reply whose guidance prefix was built on the
executing chunk switches immediately; an unexpired reply built on another chunk is
kept as a backup (newest wins) and used only when the executing chunk runs out; a
reply older than H ticks is discarded. On the Dallas path a reply takes ~45 ms
(> 2 ticks), so with a request every 2 ticks every other OR/ISR reply is built on a
chunk that has been replaced by the time it arrives: about half of their replies
are not adopted even on strong Wi-Fi (`wasted_inference_pct`).

## Validation against live QUIC (phase B)

`python -m wireless_rtc.isr.sim_validate <packet-trace run dirs>` replays the phase-B
probe trace with the live probe's workload (5.6 KB request every 40 ms, 10 ms hold,
1.2 KB reply) and compares with what live QUIC recorded on the same link at the
same time. Result in `runs/final/isr-sim-validation/phase_b_validation.json`:

| Hallway (walking) | live | simulated |
|---|---|---|
| OR adopted replies / within 160 ms / later than 1 s | 2983 / 1532 / 351 | 3059 / 1568 / 268 |
| OR adopted p50 / p95 | 157.4 ms / 7.4 s | 157.2 ms / 3.1 s |
| OR busy rejections | 2192 | 2680 |
| ISR adopted (all within 160 ms) | 1494 | 1665 |
| ISR adopted p50 / p95 | 49.8 / 155.2 ms | 51.2 / 153.1 ms |
| ISR expired cancellations / busy | 4959 / 997 | 4703 / 1098 |

On strong Wi-Fi the simulator is ~2 ms faster (p50 39.9 vs 41-42 ms live): per-packet
processing in the live Python endpoints is not modelled. The simulator underestimates
OR's worst delays (p95 3.1 s vs 7.4 s).

Two link-model choices were needed to get here and are part of the method: probes
are matched by their actual send time (nominal 5 ms slots reordered ~1 % of packets,
which QUIC reads as loss, and made OR far worse than live), and the clock offset is
removed with a fitted line, not per-window steps.

## Running

```bash
# on the GPU server, one process per task
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=src python -m wireless_rtc.isr.sim_run --config configs/isr_sim.json --tasks catcher_v3 --output-root runs/isr-sim --tag catcher_v3
python -m wireless_rtc.isr.sim_run --merge runs/isr-sim/<run1> runs/isr-sim/<run2> runs/isr-sim/<run3> --output-root runs/isr-sim --tag merged
```

`configs/isr_sim.json` selects the traces explicitly (strong desk phase A, walking
hallway phase A, 15 min each); episodes start every 7.919 s of trace time with the
same seeds for every method. Outputs: `episodes.csv` (one row per episode, with the
observation-age histogram, request outcomes and prediction errors) and `summary.csv`
(per trace, method and task: solve rate, stall %, observation age mean/p95/p99,
requests/s, busy %, wasted inference %, prediction underestimates, uplink bytes/s).

## Limitations

- The link comes from 64 B probes: size-dependent serialisation and per-packet
  processing are not modelled; packets within ~5 ms share a fate.
- The minimum RTT is split equally between directions.
- The hallway trace was recorded while walking; long outages (up to ~70 s) dominate
  parts of it, and during them every method stalls.
- The server is simulated with a fixed 10 ms inference time.
