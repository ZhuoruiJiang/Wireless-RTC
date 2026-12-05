# Network measurement session: setup and protocol

One command per location (about 15 minutes) collects everything the final project
needs from the real network. Nothing here needs a GPU or policy checkpoints.

## What it measures, and why

| Phase | Default | What it does | Question it answers |
|---|---|---|---|
| sizes | 6 min | Serial requests every 100 ms, cycling through 7 payload sizes (order rotated each round) | How latency grows with upload size (Kinetix state vs pi0.5 images) |
| cadence | 2 min | 5.6 KB requests every 20 / 100 / 500 ms, alternating 20 s blocks | Does asking more often change the chance of a slow response (power saving, per-packet loss)? |
| stream | 6 min | 5.6 KB request every 20 ms, alternating over two independent connections, not waiting for responses | Are slow responses per-request events or link outages? Also a 20 ms-resolution delay trace for the Kinetix replay |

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

Recorded throughout, automatically:

- Wi-Fi telemetry every 500 ms (RSSI, BSSID, band, channel, link rate). Works with
  English and Chinese Windows.
- ICMP echoes every 100 ms to the first router on the path to the server that
  answers (campus gateways often ignore ping) and to the server if it answers.
  Separates Wi-Fi-hop delay from TCP/SSH/server delay.
- Machine-wide TCP retransmissions and interface byte counters every 5 s.
- Before and after (outside the measurement): power plan, AC status, Wi-Fi adapter
  driver settings (roaming aggressiveness, power saving), cached list of visible
  APs, IP configuration, route and first three hops to the server.
- At the end: the Windows WLAN event log for the session (connects, disconnects,
  roams).

Payloads are random (incompressible) text, so SSH or any other compression cannot
shrink them; size on the wire equals the configured size.

## 1. Server (cybertron5), once

```bash
cd <repo on server>
git fetch origin
git switch mininet-wifi          # or: git pull --ff-only if already on it
git pull --ff-only
uv run --no-sync python -m wireless_rtc serve --host 127.0.0.1 --port 8765
```

The server must run this branch's `src/wireless_rtc/server/service.py` (serves
several connections at once; probe responses of a chosen size). It is backward
compatible with the midterm client. If port 8765 is in use, pick another port and
use it in the tunnels below.

Optional, server-side TCP view of the SSH connection over Wi-Fi (in a second
terminal; replace LAPTOP_IP with the address `who` or `ss` shows for your session):

```bash
while true; do date +%s.%N; ss -tin state established "( sport = :22 )" | grep -A1 LAPTOP_IP; sleep 1; done > ss_$(date +%Y%m%d-%H%M%S).log
```

## 2. Laptop setup, once

```powershell
git clone https://github.com/ZhuoruiJiang/Wireless-RTC.git
cd Wireless-RTC
git switch mininet-wifi
uv venv --python 3.11 .venv
uv pip install -e .
```

The measurement uses only the Python standard library; the Kinetix/JAX packages
are not needed for it.

## 3. Before each session

1. Quit VPNs, game accelerators and proxies (Tailscale, QuickFox, Clash, campus
   VPN...). The SSH connection must go straight over Wi-Fi to
   `cybertron5.csres.utexas.edu`, not through a Tailscale or VPN address. The
   route is recorded in `environment_before.json`; check it says the Wi-Fi adapter.
2. Plug in the charger, keep the lid open, disable sleep for the session. Close
   downloads, cloud sync, video calls.
3. Open two **separate** SSH tunnel windows. Separate processes give independent
   TCP connections (one SSH process multiplexes all its forwards over one
   connection). Each loop restarts the tunnel if it drops:

```powershell
while ($true) { ssh -N -o Compression=no -o ControlMaster=no -o ServerAliveInterval=5 -o ServerAliveCountMax=6 -L 8765:127.0.0.1:8765 USER@cybertron5.csres.utexas.edu; Start-Sleep 1 }
```
```powershell
while ($true) { ssh -N -o Compression=no -o ControlMaster=no -o ServerAliveInterval=5 -o ServerAliveCountMax=6 -L 8766:127.0.0.1:8765 USER@cybertron5.csres.utexas.edu; Start-Sleep 1 }
```

(If your SSH client rejects `ControlMaster`, drop that option; Windows OpenSSH
does not multiplex anyway.)

4. Two-minute smoke test at the first location:

```powershell
.venv\Scripts\python.exe -m wireless_rtc payload-sweep --setting strong --ssh-host cybertron5.csres.utexas.edu --sizes-duration-s 40 --cadence-duration-s 60 --stream-duration-s 20 --notes "smoke test" --tag smoke
```

It should print `Ping targets: {...}`, the three phases and a summary with no
errors. A run tagged `smoke` is a test; do not use it in results.

## 4. The sessions

One command per location, about 15 minutes each (14 min of measurement plus ~1 min of snapshots).
Do them on the same day, in this order, and write anything unusual in `--notes`.

```powershell
.venv\Scripts\python.exe -m wireless_rtc payload-sweep --setting strong --ssh-host cybertron5.csres.utexas.edu --notes "dorm desk, stationary" --tag strong-desk
```
```powershell
.venv\Scripts\python.exe -m wireless_rtc payload-sweep --setting weak --ssh-host cybertron5.csres.utexas.edu --notes "hallway, same spot as midterm, stationary" --tag weak-hallway
```
```powershell
.venv\Scripts\python.exe -m wireless_rtc payload-sweep --setting walking --ssh-host cybertron5.csres.utexas.edu --notes "hallway loop, slow walk, about N s per lap" --tag walking-loop
```

Optional, cellular via phone USB tethering, with Wi-Fi switched off:

```powershell
.venv\Scripts\python.exe -m wireless_rtc payload-sweep --setting cellular --no-wifi --ssh-host cybertron5.csres.utexas.edu --notes "USB tethering, carrier X" --tag cellular
```

Data volume: the sizes phase uploads up to ~0.6 GB per location (the raw-image sizes
dominate). Mind cellular data plans; for cellular you can run
`--phases cadence stream` only.

Ctrl+C stops a session cleanly: completed rows, snapshots and the summary are
still written, and the manifest is marked `interrupted`.

## 5. Results

`runs/final/payload-sweep/<setting>/test/<tag>-<UTC time>/`:

| File | Content |
|---|---|
| `manifest.json` | Settings, notes, ping targets, phase start times, status |
| `sizes.csv`, `cadence.csv`, `stream.csv` | One row per request, with Wi-Fi telemetry at send time |
| `ping_<target>.csv` | ICMP echoes |
| `wifi.csv`, `retransmissions.csv` | Background counters |
| `environment_before.json`, `environment_after.json`, `wlan_events.txt` | Environment and roaming events |
| `summary.json` | Quantiles per size and cadence; stream independence test (`p_slow_80ms_given_lag1_slow_unqueued_pct` vs `p_slow_80ms_pct`); ping vs stream coincidence; retransmission share |

Commit and push the run folders when done (`stream.csv` and `sizes.csv` go to
Git LFS through `.gitattributes`; see `docs/artifact_tracking.md`):

```powershell
git add runs/final
git commit -m "Record final network measurement sessions"
git push origin mininet-wifi
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Connection refused` at start | Tunnel not running, or server not started on that port |
| `Ping targets: none` | No router on the path answers ICMP; the session still runs without pings |
| Wi-Fi columns say `Select one adapter` | Several Wi-Fi adapters: add `--wifi-interface "WLAN"` (name from `netsh wlan show interfaces`) |
| Stream rows with `connection lost` | A tunnel dropped; the loop restarts it and the stream reconnects within ~1 s; note the time |
| Sizes phase very slow at the weak spot | Expected: raw-image uploads take long on a weak link; the phase still ends on time |
