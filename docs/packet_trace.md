# Packet-trace recording session

One command per location (about 21 minutes) records the network at packet level so that
the ISR experiments can be simulated afterwards (docs/isr_design.md, section 7). Windows
laptop; the server is the Dallas Linode (45.56.67.233), which is reachable over UDP.

## What it records

| Phase | Default | Traffic | Used for |
|---|---|---|---|
| A | 15 min | 64 B probes every 5 ms in **both** directions (independent schedules), plus a 5.6 KB request (5 datagrams) every 40 ms up and a 1.2 KB reply every 40 ms down | The trace that drives the simulator: per-packet loss and one-way delay, per direction |
| B | 5 min | The 5 ms probes in both directions, plus live QUIC **OR** (one shared stream) and **ISR** (stream per request, freshness-first cancellation), each a 5.6 KB request every 40 ms, 10 ms server hold, 1.2 KB reply | Checking the simulator against what QUIC really did on the same link |

In phase B the 5 ms probes run in a separate process, so pauses of the QUIC process
cannot stall the trace. Also: Wi-Fi telemetry every 500 ms, TCP/CPU/AC counters every 5 s, environment snapshots
before and after, the WLAN event log (laptop identifiers removed). Server logs are
fetched over SSH at the end. A preflight check stops immediately if the UDP server, the
QUIC server or SSH to the server is not reachable.

## Server (already running)

```bash
ssh root@45.56.67.233 'tmux ls; tail -3 /root/trace-logs/server.log'
```

It runs in tmux session `trace` from `/root/wrtc-isr`. To restart:

```bash
tmux kill-session -t trace
tmux new -d -s trace 'cd /root/wrtc-isr && PYTHONPATH=src /root/projects/Wireless-RTC/.venv/bin/python -m wireless_rtc packet-trace-server --log-root /root/trace-logs 2>&1 | tee -a /root/trace-logs/server.log'
```

## Laptop

From the repository root, on branch `isr-freshness-first`, with `aioquic==1.9.2`
installed in the virtual environment (`uv pip install -e .[isr]`).

Before: utexas Wi-Fi (not the phone hotspot), no VPN, no downloads or calls; charger if
possible. The laptop must stay awake with the lid open for the whole session.

Hallway (walking or stationary: say which in `--notes`; use `--setting walking` if you walk):

```powershell
$env:PYTHONPATH="src"; ..\Wireless-RTC\.venv\Scripts\python.exe -m wireless_rtc packet-trace --setting walking --tag hallway --notes "hallway by the door, walking the whole time"
```

Dorm desk:

```powershell
$env:PYTHONPATH="src"; ..\Wireless-RTC\.venv\Scripts\python.exe -m wireless_rtc packet-trace --setting strong --tag strong-desk --notes "dorm desk, stationary, on AC"
```

Short test (2 minutes, saved as development data):

```powershell
$env:PYTHONPATH="src"; ..\Wireless-RTC\.venv\Scripts\python.exe -m wireless_rtc packet-trace --setting strong --split development --tag quick --a-duration-s 60 --b-duration-s 45
```

Ctrl+C stops a session; finished rows are kept, server logs are still fetched and the
manifest is marked `interrupted`.

## Output

`runs/final/packet-trace/<setting>/<split>/<tag>-<UTC time>/`

| File | Content |
|---|---|
| `manifest.json` | Settings, notes, flows, session ids, which server logs were fetched, QUIC summary |
| `phase_a/packets_up.csv`, `packets_down.csv` | One row per datagram sent: flow, seq, fragment, send time, receive time (empty if lost), one-way delay excess |
| `phase_a/client_*.csv`, `server_*.csv` | Raw send and arrival logs of both sides |
| `phase_b/...` | Same for the probes, plus `quic_client.csv` (events), `quic_requests.csv` (every request's fate), `quic_server.csv`, `qlog/{or,isr}/*.sqlog.gz` (qlog JSON-SEQ, streamed while recording) |
| `wifi.csv`, `counters.csv`, `environment_*.json`, `wlan_events.txt` | Telemetry and environment |
| `summary.json` | Loss, loss bursts, one-way delay excess and silences per flow and direction; QUIC outcome per mode |

One-way delay excess is the receive minus send time with the minimum over a +-10 s
window removed (the laptop and server clocks are not synchronised).

The repository is public: before committing a session, open `wlan_events.txt` and the two
environment files once and check that nothing personal is left; nearby networks named
after people must be replaced.
