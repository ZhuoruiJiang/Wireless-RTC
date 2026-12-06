# Ablation results (live and simulated)

Methods (all s_min = 1, H = 8, 20 ms ticks; paired by seed):

| Method | Description |
|---|---|
| RTC | Vanilla RTC: one request in flight; delay predicted from server inference time only |
| SEQ | Wireless RTC: one request in flight; delay predicted from full response time |
| OR | Overlapping requests on one shared QUIC stream, no cancellation, adaptive window |
| OR_sp | OR + server-held prefix + compatible adoption + early backup |
| FIS | OR + independent streams + cancellation of stale requests (adaptive window as OR) |
| FIS_sp | OR_sp + the same changes as FIS |

Tasks: catcher_v3, hard_lunar_lander, mjc_walker. Live: 30 episodes per task (90 pairs);
hallway live 15 per task (45 pairs). Simulated: 30 per task (90 pairs).
Live = real Wi-Fi, laptop client, Linode Dallas server. "+ delay30 / + loss3" = real dorm
Wi-Fi plus netem on the server (30 ms each way / 3% random loss each way).
Simulated = recorded packet traces, not live Wi-Fi.

Configs: `configs/live_rtc_ablation.json` (live), `configs/isr_ablation.json` (simulated).

## Table 1: task success (%)

| Environment | Network | RTC | SEQ | OR | OR_sp | FIS | FIS_sp |
|---|---|---|---|---|---|---|---|
| Live | Dorm stable | | | | | | |
| Live | Dorm + delay30 | | | | | | |
| Live | Dorm + loss3 | | | | | | |
| Live | Weak spot (stationary) | 58.9 | 68.9 | 63.3 | 73.3 | 47.8 | **74.4** |
| Simulated | Dorm stable | | | | | | |
| Simulated | Dorm + delay30 | | | | | | |
| Simulated | Dorm + loss3 | | | | | | |
| Simulated | Hallway replay | | | | | | |

## Table 2: effect of each change (success difference in percentage points, McNemar p)

| Environment | Network | SEQ − RTC | OR − SEQ | FIS − OR | OR_sp − OR | FIS_sp − FIS | FIS_sp − SEQ |
|---|---|---|---|---|---|---|---|
| Live | Dorm stable | | | | | | |
| Live | Dorm + delay30 | | | | | | |
| Live | Dorm + loss3 | | | | | | |
| Live | Weak spot (stationary) | +10.0 (0.11) | −5.6 (0.49) | **−15.6 (0.009)** | +10.0 (0.14) | **+26.7 (<0.001)** | +5.6 (0.47) |
| Simulated | Dorm stable | | | | | | |
| Simulated | Dorm + delay30 | | | | | | |
| Simulated | Dorm + loss3 | | | | | | |
| Simulated | Hallway replay | | | | | | |

## Table 3: mechanism metrics, live (stall % / executed action age in ticks / stale-prefix switches per episode)

| Network | RTC | SEQ | OR | OR_sp | FIS | FIS_sp |
|---|---|---|---|---|---|---|
| Dorm stable | | | | | | |
| Dorm + delay30 | | | | | | |
| Dorm + loss3 | | | | | | |
| Weak spot (stationary) | 5.9 / 4.0 / 0 | 7.7 / 4.0 / 0 | 10.9 / 3.2 / 84 | 12.0 / 3.3 / 0 | 12.2 / 3.3 / 83 | 11.7 / 3.2 / 0 |

## Superseded run (older code, do not pair with the tables above)

Live, dorm stable, run before fis-adaptive 4e6cdb6 (FIS/FIS_sp used the time-based
upload-stuck cancellation; OR had no backpressure difference). 90 pairs per method:

| RTC | SEQ | OR | OR_sp | FIS | FIS_sp |
|---|---|---|---|---|---|
| 66.7 | 67.8 | 63.3 | 78.9 | 58.9 | 81.1 |

Paired: OR_sp − OR +15.6 (p = 0.024), FIS_sp − FIS +22.2 (p = 0.0008), FIS_sp − SEQ +13.3 (p = 0.043).
Stale-prefix switches per episode: OR and FIS 97, OR_sp and FIS_sp 0.

Folders: `runs/final/live-rtc/strong/test/ablation-dorm-20261206-023620-254459Z` (catcher_v3 and
hard_lunar_lander episodes 0–24, mjc_walker 0–13; stopped by a control timeout),
`ablation-dorm-resume-walker-20261206-025438-404007Z` (mjc_walker 14–29),
`ablation-dorm-resume-25to29-20261206-030156-231195Z` (catcher_v3 and hard_lunar_lander 25–29).

## Run folders

| Row | Folders |
|---|---|
| Live, weak spot (stationary) | `runs/final/live-rtc/weak/test/ablation-weak-20261206-040609-426214Z` (commit f811ef5; RSSI p10/p50/p90 -79/-78/-75 dBm, 1 AP switch; roaming aggressiveness Lowest; `ablation-weak-20261206-034135-160557Z` is an aborted start with no episodes) |
