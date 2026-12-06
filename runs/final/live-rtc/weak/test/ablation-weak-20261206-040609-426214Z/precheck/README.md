# Pre-check measurements before the weak-spot run

Laptop at a stationary spot on campus Wi-Fi, before `ablation-weak-20261206-040609-426214Z`.
`*-ping.txt`: Windows `ping -n N -w 1000 <server>` (one ICMP echo per second to the Linode server).
`*-wifi.txt`: `netsh wlan show interfaces` sampled every 3-5 s (AP id truncated, RSSI in dBm).

| Files | What |
|---|---|
| 1, 2 | first spot: 60 s, then 30 s |
| 3, 4 | second spot (moved a few metres): 60 s, then 3 min in 30 s windows |
| 5 | second spot after a short break: the laptop had roamed to another AP |
| 6 | after setting the adapter's roaming aggressiveness to Lowest: 3 min |
| 7, 8 | final spot (moved again), 60 s twice; the run started right after 8 |

The run's own network records are in the parent folder: `wifi.csv`, `packet_trace/`,
`requests.csv`, `server_requests.csv`. `console.log` is the client's terminal output.
