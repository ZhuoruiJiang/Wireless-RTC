# Ablation results (live and simulated)

Methods (all s_min = 1, H = 8, 20 ms ticks; paired by seed):

| Method | Description |
|---|---|
| RTC | Vanilla RTC: one request in flight; delay predicted from server inference time only |
| SEQ | Wireless RTC: one request in flight; delay predicted from full response time |
| OR | Overlapping requests on one shared QUIC stream, no cancellation, adaptive window |
| OR_sp | OR + server-held prefix + compatible adoption + early backup |
| FIS | OR + independent streams + cancellation of stale requests (adaptive window as OR) |
| FIS_compat | FIS + compatible adoption + early backup (no server-held prefix) |
| FIS_sp | OR_sp + the same changes as FIS |

Tasks: catcher_v3, hard_lunar_lander, mjc_walker. Live: 30 episodes per task (90 pairs);
hallway live 15 per task (45 pairs). Simulated: 30 per task (90 pairs).
Live = real Wi-Fi, laptop client, Linode Dallas server. "+ delay30 / + loss3" = real dorm
Wi-Fi plus netem on the server (30 ms each way / 3% random loss each way).
Simulated = recorded packet traces, not live Wi-Fi.

Configs: `configs/live_rtc_ablation.json` (live), `configs/isr_ablation.json` (simulated).

## Table 1: task success (%)

| Environment | Network | RTC | SEQ | OR | OR_sp | FIS | FIS_compat | FIS_sp |
|---|---|---|---|---|---|---|---|---|
| Live | Dorm stable | 65.6 | 67.8 | 61.1 | **82.2** | 58.9 | 54.4 | 80.0 |
| Live | Dorm + delay30 | 0.0 | 0.0 | 13.3 | 23.3 | 14.4 | 12.2 | **25.6** |
| Live | Dorm + loss3 | 45.6 | **50.0** | 25.6 | 16.7 | 37.8 | 43.3 | **50.0** |
| Live | Weak spot (stationary) | 58.9 | 68.9 | 63.3 | 73.3 | 47.8 | — | **74.4** |

## Table 2: effect of each change (success difference in percentage points, McNemar p)

| Environment | Network | SEQ − RTC | OR − SEQ | OR_sp − OR | FIS_sp − FIS | FIS_compat − FIS | FIS_sp − FIS_compat | FIS_sp − OR_sp | FIS_sp − SEQ |
|---|---|---|---|---|---|---|---|---|---|
| Live | Dorm stable | +2.2 (0.84) | −6.7 (0.39) | **+21.1 (0.001)** | **+21.1 (0.001)** | −4.4 (0.45) | **+25.6 (<0.001)** | −2.2 (0.77) | +12.2 (0.08) |
| Live | Dorm + delay30 | 0.0 (1.0) | **+13.3 (<0.001)** | +10.0 (0.11) | +11.1 (0.08) | −2.2 (0.62) | **+13.3 (0.03)** | +2.2 (0.79) | **+25.6 (<0.001)** |
| Live | Dorm + loss3 | +4.4 (0.61) | **−24.4 (<0.001)** | −8.9 (0.13) | +12.2 (0.08) | +5.6 (0.46) | +6.7 (0.34) | **+33.3 (<0.001)** | 0.0 (1.0) |
| Live | Weak spot (stationary) | +10.0 (0.11) | −5.6 (0.49) | +10.0 (0.14) | **+26.7 (<0.001)** | — | — | +1.1 (1.0) | +5.6 (0.47) |

FIS − OR (independent streams + cancellation): dorm stable −2.2 (p = 0.80), dorm + delay30 +1.1 (p = 1.0), dorm + loss3 **+12.2 (p = 0.035)**, weak spot −15.6 (p = 0.009).

Dorm + delay30: FIS_compat adopts almost no reply directly (1 per episode) because, without the server-held prefix, replies arrive incompatible with the executing chunk; it runs on early backups instead (93 backup switches per episode).

## Table 3: mechanism metrics, live (stall % / executed action age in ticks / stale-prefix switches per episode)

| Network | RTC | SEQ | OR | OR_sp | FIS | FIS_compat | FIS_sp |
|---|---|---|---|---|---|---|---|
| Dorm stable | 0 / 3.9 / 0 | 0 / 3.9 / 0 | 0.3 / 3.0 / 98 | 1.8 / 3.0 / 0 | 0.2 / 3.0 / 100 | 0.5 / 3.0 / 0 | 0.8 / 3.0 / 0 |
| Dorm + delay30 | 63.1 / 5.8 / 0 | 63.3 / 5.8 / 0 | 4.3 / 5.8 / 93 | 4.6 / 5.8 / 0 | 4.6 / 5.8 / 94 | 4.3 / 5.8 / 0 | 4.7 / 5.8 / 0 |
| Dorm + loss3 | 7.4 / 4.4 / 0 | 7.4 / 4.3 / 0 | 25.3 / 4.6 / 39 | 26.6 / 4.6 / 0 | 5.3 / 4.1 / 54 | 4.8 / 4.0 / 0 | 4.5 / 4.1 / 0 |
| Weak spot (stationary) | 5.9 / 4.0 / 0 | 7.7 / 4.0 / 0 | 10.9 / 3.2 / 84 | 12.0 / 3.3 / 0 | 12.2 / 3.3 / 83 | — | 11.7 / 3.2 / 0 |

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
| Live, dorm + loss3 | `runs/final/live-rtc/strong/test/ablation7-netem-loss3-20261206-060558-812066Z` (commit 3f16863; netem random loss 3 % each way on the server) |
| Live, dorm + delay30 | `runs/final/live-rtc/strong/test/ablation7-netem-delay30-20261206-052453-674237Z` (commit 3f16863; netem 30 ms each way on the server) |
| Live, dorm stable | `runs/final/live-rtc/strong/test/ablation7-dorm-20261206-045045-971559Z` (commit 3f16863; all 630 episodes; packet trace not recorded, see manifest) |
| Live, weak spot (stationary) | `runs/final/live-rtc/weak/test/ablation-weak-20261206-040609-426214Z` (commit f811ef5; RSSI p10/p50/p90 -79/-78/-75 dBm, 1 AP switch; roaming aggressiveness Lowest; `ablation-weak-20261206-034135-160557Z` is an aborted start with no episodes) |
