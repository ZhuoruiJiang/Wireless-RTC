# Network measurement session: setup and protocol

One command per location (about 16 minutes) collects everything the final project
needs from the real network. No GPU or policy checkpoints are needed. Windows
laptop only (English or Chinese Windows); the server can be any Linux machine.

## What it measures, and why

| Phase | Default | What it does | Question it answers |
|---|---|---|---|
| sizes | 5 min | Serial requests every 100 ms, cycling through 7 payload sizes (order rotated each round) | How latency grows with upload size (Kinetix state vs pi0.5 images) |
| cadence | 4 min | 5.6 KB requests every 20 / 100 / 500 ms in alternating 15 s blocks; pings paused | Does asking more often change the chance of a slow response? (500 ms has few samples: compare medians there) |
| stream | 6 min | 5.6 KB request every 20 ms, alternating over two independent connections, never waiting | Are slow responses per-request events or link outages? Also a 20 ms delay timeline for the Kinetix replay |

Sizes (`configs/payload_sweep.json`; JPEG sizes approximate, raw sizes exact):

| Condition | Upload | Download | Emulates |
|---|---|---|---|
| state_binary | 1 KB | 1.2 KB | Kinetix state as float32 binary |
| kinetix_json | 5.6 KB | 1.2 KB | Current Kinetix request (midterm) |
| jpeg_1cam | 16 KB | 6.4 KB | One 224x224 JPEG + state; pi0.5 chunk (50x32 float32) |
| jpeg_3cam | 48 KB | 6.4 KB | Three JPEG cameras |
| raw_1cam | 148 KB | 6.4 KB | One raw 224x224x3 camera (as openpi sends it) |
| raw_2cam | 295 KB | 6.4 KB | Two raw cameras (DROID) |
| raw_4cam | 589 KB | 6.4 KB | Four raw cameras (ALOHA) |

Also recorded automatically: Wi-Fi telemetry every 500 ms (RSSI, BSSID, band,
channel, link rate); ICMP echoes every 100 ms to the first router on the path that
answers ping, and to the server if it answers; server receive/reply timestamps on
every request; TCP retransmissions, interface bytes, CPU load and AC power every
5 s; environment before and after (power plan, adapter settings, visible APs,
route, SSH connections); the WLAN event log of the session (connects, roams).
Personal identifiers (this laptop's MAC addresses, computer name, user name,
802.1X identity) are removed from the saved logs; AP BSSIDs and SSIDs are kept.
Payloads are random, so nothing on the path can compress them.

A preflight check runs first: if a tunnel is down or the server is an old version,
the command stops immediately with a message, before measuring anything.

## 1. Prerequisites

- SSH key login to the server works without a password prompt
  (`ssh USER@SERVER echo ok` prints `ok`). The tunnel loops below refuse to prompt.
- `uv` and Git (with Git LFS: `git lfs install`) on both machines.

## 2. Server, once per day

```bash
cd <repo on server>
git fetch origin
git switch final-network-experiments
git pull --ff-only
tmux new -s probe        # keeps the server alive if your SSH session drops
uv run --no-sync python -m wireless_rtc serve --host 127.0.0.1 --port 8765
# detach with Ctrl+B then D; reattach later with: tmux attach -t probe
```

If port 8765 is taken, use another port here and in every command below. The
server change is backward compatible with the midterm clients.

Optional, server-side TCP statistics of the SSH connections (another tmux window;
LAPTOP_IP = the address `ss -tn state established "( sport = :22 )"` shows for you):

```bash
while true; do date +%s.%N; ss -tin state established "( sport = :22 )" | grep -A1 LAPTOP_IP; sleep 0.2; done > ss_$(date +%Y%m%d-%H%M%S).log
```

## 3. Laptop, once

```powershell
git clone https://github.com/ZhuoruiJiang/Wireless-RTC.git
cd Wireless-RTC
git switch final-network-experiments
uv venv --python 3.11 .venv
uv pip install -e .
```

## 4. Before each session

1. Quit VPNs, accelerators and proxies (Tailscale, QuickFox, Clash, campus VPN).
   SSH must go straight to `cybertron5.csres.utexas.edu` over Wi-Fi.
2. Charger plugged in, lid open, sleep disabled; no downloads, cloud sync or calls.
3. Two **separate** PowerShell windows, one tunnel each (separate processes =
   independent TCP connections). Each loop restarts its tunnel and logs restarts:

```powershell
while ($true) { "$(Get-Date -Format o) start" >> tunnel_8765.log; ssh -4 -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o Compression=no -o ServerAliveInterval=5 -o ServerAliveCountMax=6 -L 8765:127.0.0.1:8765 USER@cybertron5.csres.utexas.edu; "$(Get-Date -Format o) exit $LASTEXITCODE" >> tunnel_8765.log; Start-Sleep 1 }
```
```powershell
while ($true) { "$(Get-Date -Format o) start" >> tunnel_8766.log; ssh -4 -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o Compression=no -o ServerAliveInterval=5 -o ServerAliveCountMax=6 -L 8766:127.0.0.1:8765 USER@cybertron5.csres.utexas.edu; "$(Get-Date -Format o) exit $LASTEXITCODE" >> tunnel_8766.log; Start-Sleep 1 }
```

4. Smoke test (2 minutes; saved as development data, not results):

```powershell
.venv\Scripts\python.exe -m wireless_rtc payload-sweep --setting strong --split development --ssh-host cybertron5.csres.utexas.edu --sizes-duration-s 30 --cadence-duration-s 45 --stream-duration-s 20 --notes "smoke test" --tag smoke
```

It should pass preflight, print `Ping targets: {...}`, the three phases and a
summary without errors.

## 5. The sessions

One command per location, same day, in this order. Put anything unusual in `--notes`.

```powershell
.venv\Scripts\python.exe -m wireless_rtc payload-sweep --setting strong --ssh-host cybertron5.csres.utexas.edu --notes "dorm desk, stationary" --tag strong-desk
```
```powershell
.venv\Scripts\python.exe -m wireless_rtc payload-sweep --setting weak --ssh-host cybertron5.csres.utexas.edu --notes "hallway, same spot as midterm, stationary" --tag weak-hallway
```
```powershell
.venv\Scripts\python.exe -m wireless_rtc payload-sweep --setting walking --ssh-host cybertron5.csres.utexas.edu --notes "hallway loop, slow walk, about N s per lap" --tag walking-loop
```

Optional, cellular via phone USB tethering with Wi-Fi off (first check that
`ssh USER@cybertron5.csres.utexas.edu echo ok` works over cellular):

```powershell
.venv\Scripts\python.exe -m wireless_rtc payload-sweep --setting cellular --no-wifi --phases cadence stream --ssh-host cybertron5.csres.utexas.edu --notes "USB tethering, carrier X" --tag cellular
```

Optional if time allows: repeat a short strong-desk session at the end
(`--sizes-duration-s 120 --cadence-duration-s 0 --phases sizes stream --stream-duration-s 120 --tag strong-desk-repeat`)
to check how much conditions drifted during the day.

Data volume: the sizes phase uploads up to ~0.5 GB per location.

Ctrl+C stops a session: finished rows are already on disk, then it waits for the
last responses (Ctrl+C again skips that), takes the after-snapshot and writes the
summary; the manifest is marked `interrupted`.

## 6. Results

`runs/final/payload-sweep/<setting>/test/<tag>-<UTC time>/`:

| File | Content |
|---|---|
| `manifest.json` | Settings, notes, ping targets, phase start times, stream connection events, status |
| `sizes.csv`, `cadence.csv`, `stream.csv` | One row per request (stream: per 20 ms slot, including skipped slots), with Wi-Fi telemetry and server timestamps |
| `ping_<target>.csv` | ICMP echoes |
| `wifi.csv`, `counters.csv` | Background telemetry and counters |
| `environment_before.json`, `environment_after.json`, `wlan_events.txt` | Environment and roaming events (identifiers removed) |
| `summary.json` | Quantiles per size and cadence; stream: `p_slow_80ms_given_lag1_slow_pct` vs `p_slow_80ms_pct` (independence test) with pair counts; ping during slow vs all requests; retransmissions; CPU |

Also copy `tunnel_8765.log` and `tunnel_8766.log` into the run folder of that session.

The repository is public. Before pushing, open `wlan_events.txt` and the two
environment files once and check nothing personal is left. Then:

```powershell
git add runs/final
git commit -m "Record final network measurement sessions"
git push origin final-network-experiments
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Preflight failed: port ...` | That tunnel is not running, or the server is not started on that port |
| `Preflight failed: ... old version` | Server not on branch `final-network-experiments`, or not restarted after pulling |
| `Ping targets: none` | No router on the path answers ping; the session still runs without pings |
| Wi-Fi columns say `Select one adapter` | Several Wi-Fi adapters: add `--wifi-interface "Wi-Fi"` (name from `netsh wlan show interfaces`) |
| Stream rows `skipped_down` / `connection lost` | A tunnel dropped; its loop restarts it and the stream reconnects by itself; the other connection keeps its 20 ms schedule |
