# 录制真实 Wi‑Fi，并用它模拟 SEQ / OR / IS / FIS

分支 `isr-freshness-first`。方法定义见 `docs/isr_design.md`。

| 方法 | 全称 | 做法 |
|---|---|---|
| SEQ | Sequential | 每 s_min 步最多一个请求在途，等回复到了才发下一个（固定 s_min 单请求基线） |
| OR | Overlap Requests | 每 s_min 步发一个、不等回复；所有请求共用一条有序 stream |
| IS | Independent Streams | 同 OR，但每个请求一条独立 stream；旧请求照常重传、照常推理（消融） |
| FIS | Freshness-first Independent Streams | 同 IS，再加上新的优先：过期或被取代的请求和回复直接取消，服务器跳过旧观测 |

每一步只比前一个多一处改动：SEQ → OR（重叠发送）→ IS（独立 stream）→ FIS（丢弃旧数据）。之前的文档和录制数据中，FIS 曾叫 ISR，IS 曾叫 ISR-A，SEQ 曾叫 B0。

---

## 1. 录制

### Overview

机器人通过 Wi‑Fi 向远端服务器请求动作块，网络差时回复会丢、会晚，比较不同请求方法时必须让它们面对**同一段网络**。所以我们录的是**网络本身**，而不是某个协议的表现：

- 笔记本（Wi‑Fi 端）和一台公网服务器之间，**两个方向**各自每 5 ms 发一个小 UDP 包。
- 两端都记下每个包的发送时间和到达时间，于是对每个 5 ms、每个方向，都知道**丢没丢、单向延迟多少**。

一次录制分两段：

| 阶段 | 时长 | 内容 | 用途 |
|---|---|---|---|
| A | 15 min | 双向 5 ms 小包，加上请求大小（5.6 KB）和回复大小（1.2 KB）的包，每 40 ms 一次 | 模拟器使用的网络 trace |
| B | 5 min | 双向 5 ms 小包，同时跑**真实的** QUIC OR 和 FIS | 检验模拟器准不准 |

已录的三份数据（`runs/final/packet-trace/`）：

| 场景 | 信号 / AP 切换 | 丢包（上 / 下） | 最长断网 |
|---|---|---|---|
| 宿舍桌前，静止 | 82–84 %，0 次 | 0 % / 0 % | 0 |
| 门口走廊，**边走边测** | 中位 30 %，37 次（7 个 AP） | A 段 16.7 % / 15.8 %；B 段 24.3 % / 24.5 % | 约 70 s，双向同时 |

### Implementation details

**为什么用 Linode 而不用 cybertron5。** cybertron5 的 UDP 进出都被系里网络挡住（测试：3 个端口各发 100 个包，服务器收到 0 个；`tailscale netcheck` 显示 `UDP: false`），而 QUIC 走 UDP。所以服务器端用 Linode Dedicated 4 GB（Dallas，Ubuntu 24.04，公网 IPv4），从宿舍到它的 RTT 约 25 ms。

**服务器端准备**

1. 防火墙放行 TCP 22、UDP 47000（trace）、UDP 4433（QUIC）。
2. 用 SSH key 登录 root；安装 `uv`、Python 3.11；`uv pip install aioquic==1.9.2`。
3. 在 tmux 里启动服务：

```bash
PYTHONPATH=src python -m wireless_rtc packet-trace-server --log-root /root/trace-logs
```

**笔记本端（Windows）**

- 仓库根目录下执行 `uv pip install -e .[isr]`，安装 aioquic 1.9.2。
- 连 utexas Wi‑Fi，关闭 VPN。全程不要合盖。
- 运行下面这条命令。走动时用 `--setting walking`，静止时用 `strong` 或 `weak`：

```powershell
$env:PYTHONPATH="src"; python -m wireless_rtc packet-trace --setting walking --tag hallway --notes "..."
```

运行流程：自检（UDP、QUIC、SSH 是否都通）→ 环境快照 → 预热 10 s → A 段 → 预热 10 s → B 段 → 环境快照 → 用 scp 取回服务器日志 → 生成 `summary.json`。

**包格式。** 包头大端序，依次是：`"WRPT"`、session u32、flow u8、kind u8、fragment u16、fragments u16、seq u32、发送方 wall-clock send_ns u64，后面用随机字节填充。

**各条流**（`network/packet_trace.py`）

| flow | 方向 | 周期 | 每次的包 | 偏移 |
|---|---|---|---|---|
| 1 up_small | 笔记本 → 服务器 | 5 ms | 1 × 64 B | 0 |
| 2 down_small | 服务器 → 笔记本 | 5 ms | 1 × 64 B | 2.5 ms |
| 3 up_request | 上行 | 40 ms | 5 × 1133 B | 1 ms |
| 4 down_reply | 下行 | 40 ms | 1 × 1230 B | 21 ms |

上下行**各自按自己的时间表发送**，所以上行丢包不会导致缺少下行样本。服务器以收到的上行包的源地址作为下行目的地，漫游换地址后会自动跟上。

**时钟。** 笔记本启动时读一次 wall clock，之后用 `perf_counter` 往前推，避免录制中途时间跳变；服务器用 NTP。两端时钟偏移留到分析阶段处理。

**B 段的 QUIC 对照**（`isr/live_quic.py`）

- OR 和 FIS 各开一条 QUIC 连接，各自每 40 ms 发一个 5664 B 的请求，两者错开 20 ms。
- 服务器每条连接只有一个推理槽：接受的请求保持 10 ms 后回 1230 B，忙时回 64 B 的拒绝消息，不排队。
- OR 所有请求共用一条 stream；FIS 每个请求一条 stream，并按 `isr/logic.py` 的规则取消过期请求。
- qlog 边记录边写入 gzip（`.sqlog.gz`）。

**录制中发现、已经修好的问题**

| 问题 | 修法 |
|---|---|
| Windows 上 Python 3.11 的 asyncio 时钟精度约 15.6 ms：服务器的 10 ms 保持时间会立即触发，aioquic 的计时器也不准 | 事件循环改用 `perf_counter` 计时，并设置 `_clock_resolution = 1e-6` |
| aioquic 自带的 qlog 记录全部存在内存里，越积越多，Python 回收内存时整个进程停住 86–290 ms | 改为边记录边写盘；B 段的 5 ms 小包放到单独进程 |
| 拍完快照后约 30 s 几乎没有流量，Wi‑Fi 网卡在之后约 7 s 内一批一批地送包 | 每段开始前先发 10 s 小包预热，预热数据不参与分析 |
| 服务器日志每 2000 行才写一次盘，取日志时最后一段还在内存里，被当成丢包 | 改成每秒写一次盘 |
| FIS“上传 40 ms 未确认就取消”在 30 ms RTT 的路径上会误取消正常请求 | 期限改为 QUIC 的 PTO（smoothed RTT + 4 × RTT var + max_ack_delay），最少 40 ms |

**输出**（`runs/final/packet-trace/<setting>/<split>/<tag>-<UTC>/`）

- `phase_*/packets_{up,down}.csv`：每个发出的包一行，包含 send_ns、recv_ns（丢失则为空），以及相对 ±10 s 窗口最小值的 excess。
- 两端各自的原始收发记录。
- `phase_b/quic_requests.csv`：每个 QUIC 请求的最终结果。
- `wifi.csv`、`counters.csv`、环境快照（本机 MAC、主机名、用户名已去除）。
- `manifest.json`、`summary.json`。

---

## 2. 模拟器

### Overview

模拟器把录到的网络当作一条**可以回放的网线**，在上面跑完整的实验：

```
Kinetix 机器人 ─ 控制循环（每 20 ms）─ QUIC 客户端 ═╗
                                                   ║  每个数据包：查录制时同一时刻、同一方向的探测包
                                                   ║  → 照样丢掉，或照样延迟
Kinetix 策略（真实推理） ─ 单槽推理服务器 ─ QUIC 服务端 ═╝
```

- **网络**：每个 QUIC 数据包按录制数据丢掉或延迟。所有方法看到的网络完全相同。
- **协议**：两个真实的 aioquic 端点，重传、拥塞控制、计时器都来自真实实现。
- **机器人和策略**：真实的 Kinetix 物理仿真和 checkpoint，不做简化。
- **时间**：逻辑时间，不真的等待，所以运行快、结果可完全复现。

**OR 用单条 QUIC stream 实现，而不是 TCP。** 原系统的 OR 跑在 TCP 上。模拟中让 OR 和 FIS 共用同一个传输栈（QUIC）、同一段网络，两者只差一处：OR 所有请求共用一条有序 stream，FIS 每个请求一条独立 stream、过期即丢。这样 FIS 的改善可以完全归因于这一处设计。

单条 QUIC stream 与 TCP 语义相同：可靠、按序交付，一个包丢失时，后面的数据都要等它重传（队头阻塞）。两项证据：

- 录制的真实 TCP 数据（`runs/final/payload-sweep`，stream 阶段）中，同一条连接上后发的请求从未比先发的先到；慢请求被放出后，紧随其后的请求有 74 % 在 5 ms 内一起到达。
- 单 stream QUIC 的 OR 在模拟中的回复延迟中位数，与走廊真实测量只差 0.2 ms（见下方对比表）。

**每个 tick（20 ms）做四件事**

1. 把网络推进到这个 tick，期间到达的回复按规则处理。
2. FIS 取消已经过期的请求。
3. 按方法决定是否发请求（每 4 个 tick 一次；SEQ 还要求没有在途请求）。
4. 执行一步动作。如果动作块已经用完，就执行零动作（stall）。

**可信度。** 把 B 段的 trace 放进模拟器，用跟真实 QUIC 完全相同的设置重跑，结果对比（走廊）：

| | 真实 | 模拟 |
|---|---|---|
| OR 回复延迟 p50 / p95 | 157.4 ms / 7.4 s | 157.2 ms / 3.1 s |
| OR 160 ms 内到达的回复 | 1532 | 1568 |
| FIS 回复延迟 p50 / p95 | 49.8 / 155.2 ms | 51.2 / 153.1 ms |
| FIS 被采用的回复 | 1494 | 1665 |

宿舍场景下，模拟的回复延迟比真实快约 2 ms（没有模拟每个包的软件处理开销）。OR 最慢的那部分回复，模拟偏乐观。完整对比见 `runs/final/isr-sim-validation/phase_b_validation.json`。

### Implementation details

代码在 `src/wireless_rtc/isr/`，共约 1200 行。

**链路模型**（`trace_link.py`，125 行）

1. 读 A 段的 flow 1 和 flow 2，每个探测包包含：实际发送时间（相对本方向第一个包）、原始时间差 raw = recv − send。
2. **去掉时钟偏移。** 每 10 s 窗口取 min(up raw) 和 min(down raw)：
   - 两者之和是该窗口的最小 RTT；
   - 两者之差的一半是时钟偏移（假设两个方向的最小单向延迟相等）。

   选最小 RTT ≤ 中位数 + 10 ms 的窗口，对偏移随时间做线性拟合（实测漂移约 −22 到 −27 ppm），然后：
   - 上行单向延迟 = raw − 偏移；
   - 下行单向延迟 = raw + 偏移。
3. **决定一个模拟包的命运。** 模拟包在时刻 t 发出时，取该方向**实际发送时间 ≥ t 的第一个探测包**：
   - 该探测包丢失、发送失败，或延迟超过 10 s → 模拟包丢弃；
   - 否则模拟包的延迟 = (探测包发送时间 − t) + 探测包的单向延迟。录制时发送端被卡住的情况，也会因此被复现。
4. trace 用完后从头循环。

必须按**实际发送时间**匹配：若假设探测包严格每 5 ms 发一个，会造成约 1 % 的包后发先到（实测真实链路 < 0.01 %），QUIC 会把这些当成丢包，导致 OR 被模拟得比真实严重得多。

**QUIC 传输**（`sim_quic.py`，181 行）

- 两个 aioquic 1.9.2 的 `QuicConnection`，一个客户端、一个服务端，自签名证书。
- 用一个事件堆（按时间排序）驱动：数据包到达、应用事件（如“推理完成”）、连接计时器。
- 每个发出的数据包经过 `link.fate()`，并且同一方向强制先进先出。
- 主时钟用**秒**：计时器换算成毫秒再换回来，会差 2e-16 s，aioquic 认为还没到期就不处理，导致死循环。
- 每个 trial 新建连接：在预热开始前 1 s，在无丢包链路上完成握手（单向 12.5 ms），然后切换到 trace。

**客户端和服务器规则**（`sim_endpoints.py` 204 行，`logic.py` 196 行）

| | SEQ / OR | IS | FIS |
|---|---|---|---|
| stream | 所有请求共用一条 | 每个请求一条（请求和回复都带 FIN） | 同 IS |
| 采用新回复时，更旧的在途请求 | 保留 | 保留 | `RESET_STREAM` + `STOP_SENDING` |
| 发新请求时，上传未被确认超过 PTO 的旧请求 | 保留 | 保留 | 取消 |
| 观测 tick + 8 ≤ 当前 tick 的请求 | 保留 | 保留 | 取消 |
| 服务器收到的观测不比已推理过的新 | 照常推理 | 照常推理 | 跳过并 reset |
| 服务器发出新回复时，更旧的、还在发送中的回复 | 继续发 | 继续发 | reset |

- 服务器只有一个推理槽：忙时回 64 B 的拒绝消息；接受的请求在 10 ms 后回复。
- 消息里 payload 对象（观测、动作块）跟字节流分开传递：数据包只携带真实大小的字节（请求 5664 B、回复 1230 B），最后一个字节到达时再把对象交给对方。

**控制循环**（`sim_run.py`，401 行）

- H = 8，所有方法 s_min = 4（RTC 原文默认值）。
- SEQ（固定 s_min 单请求基线）同时只有一个请求在途；如果 32 个 tick 还没有回复，就当作丢失。OR、IS、FIS 每 4 个 tick 发一次，不等回复。
- 引导前缀：
  - previous = 当前块剩余动作，不足部分用零补齐；
  - d = min(预测步数, 剩余步数)；
  - 预测步数 = 最近 8 个请求延迟的 p50，再用 `ceil(/20 ms)` 换算成 tick；
  - 计算 p50 时，还没收到回复的请求用“已经等了多久”作为下界参与，服务器拒绝的请求不参与；没有历史时用 60 ms；
  - 消融版本固定 d = 4（RTC 原文默认值）。
- 回复的采用规则：
  - 前缀基于当前正在执行的块 → 立即切换；
  - 基于别的块且还没过期 → 保留为备用（只保留最新的一个），当前块用完时才切换过去；
  - 已经超过 8 个 tick → 丢弃。
- 策略：`KinetixPolicy.infer`（guided RTC）。采样随机数 = fold_in(fold_in(key(seed), 2), 观测 tick)，保证不同方法对同一个观测得到相同的采样。

**年龄测量**

每个请求都记录以下时间点：发送、到达服务器、开始推理、发出回复、回复到达客户端、被采用的 tick。由此得到三层指标：

| 指标 | 定义 |
|---|---|
| 回复年龄 | 回复被采用的 tick 时刻 − 它的观测时刻（ms） |
| 年龄构成 | 回复年龄 = 上传（含重传）+ 服务器等待 + 推理 + 下载（含重传）+ 等待下一个 tick |
| 执行时年龄 | 每执行一步动作，所在块的观测已经旧了几个 tick；动作块用完算作 stall |

另外统计**严重迟到**的回复占比：回复延迟比“trace 的最小 RTT 中位数 + 推理时间”多出 40 ms 以上。

**预热**

真实的机器人会一直连着服务器。为了模拟这种状态，每个 trial 开始前 5 s，同一种方法就按自己的节奏发请求。预热期间的请求只走网络：不带观测、不推理、回复也不执行，也不计入任何统计。它的作用是让 QUIC 的状态（RTT 估计、拥塞窗口）和延迟预测进入稳定状态。

**Trial**

- 一个 trial = (条件, 任务, 起点 e)。每个 trial 里，所有方法各跑一个 episode，网络窗口和种子都相同，因此可以按 trial 逐对比较。
- 种子 = 42 + e。
- 起点 = e × 5 s，覆盖整段 trace，每个窗口只用一次。每段 900 s 的 trace 得到 178 个 trial。
- episode 开始时刻 = 起点 + 1 s 握手 + 5 s 预热。
- 三个任务的 episode 实测都很短：平均 51–67 步，也就是 1–1.5 s，最长 256 步（5.1 s）。

**实验配置**（`configs/isr_sim.json`）

- 条件：`strong`（宿舍 A 段）、`walking`（走廊 A 段），各 900 s。
- 任务：Kinetix 全部 12 个关卡：grasp_easy、catapult、cartpole_thrust、hard_lunar_lander、mjc_half_cheetah、mjc_swimmer、mjc_walker、h17_unicycle、chain_lander、catcher_v3、trampoline、car_launch。每个关卡使用官方 epoch-24 checkpoint。
- 方法：SEQ、OR、IS、FIS（s_min = 4），以及各自固定 d = 4 的版本。
- 规模：宿舍跑 4 个主方法，走廊跑 4 个主方法加 4 个固定 d = 4 的消融版：(4 + 8) × 12 个任务 × 178 个 trial = 25,632 个 episode。宿舍网络的延迟几乎恒定，预测出的 d 本来就稳定，所以只在走廊做消融。

**人为丢包**（`configs/isr_sim_loss.json`，后续再跑）

在宿舍 trace 上，每个数据包（两个方向独立）再以概率 p 随机丢弃，p 取 1 %、2 %、5 %，用来单独展示“单个包丢失、需要重传”的情况。丢包随机数按 (episode 种子, 条件名) 播种，所有方法相同。由于各方法发出的包不同，实际丢掉的包在统计上相同，但不会逐包一致。

**输出**
- `episodes.csv`：每个 episode 一行，包括成功与否、stall、执行时年龄直方图、平均回复年龄、请求结果。
- `replies.csv`：每个请求一行，包括全部时间点、最终结果（采用 / 备用采用 / 不兼容 / 过期 / 被拒绝 / 被取消 / 无回复）、回复年龄及其构成。
- `summary.csv`：每个 (条件, 方法, 任务) 一行，包括成功率、stall %、执行时年龄均值 / p95 / p99、回复年龄 p50 / p95 / p99、各构成部分的均值和 p95、严重迟到 %、每秒请求数、服务器拒绝 %、浪费的推理 %、d 低估 %、上行字节数。

**运行**（GPU 服务器；每个任务一个进程）

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=src python -m wireless_rtc.isr.sim_run --config configs/isr_sim.json \
    --tasks catcher_v3 --output-root runs/isr-sim --tag catcher_v3
python -m wireless_rtc.isr.sim_run --merge runs/isr-sim/<各任务的 run> --output-root runs/isr-sim --tag merged
python -m wireless_rtc.isr.sim_validate runs/final/packet-trace/strong/test/strong-desk-phaseb-* \
    runs/final/packet-trace/walking/test/hallway-*            # 复现上面的对比
```

每个 episode 约 0.5–2 s（含预热）。

**测试**：`python -m unittest tests.test_isr_logic tests.test_packet_trace tests.test_live_quic tests.test_isr_sim`，共 28 个。

**当前状态和已知限制**

- 完整实验**尚未运行**，等确认配置后再跑。
- 到 Dallas 的回复约 45 ms，小于请求间隔 80 ms（s_min = 4），所以正常情况下每个回复都基于当前块。（之前用 s_min = 2 时，间隔只有 40 ms，约一半回复会因此不能采用。）
- 回复年龄按 20 ms 的 tick 边界取值，各构成部分是连续时间。
- 探测包只有 64 B，不模拟包大小对传输时间的影响；时间相差几毫秒以内的包会共享同一个命运；最小 RTT 被平均分给两个方向。
- 走廊数据是边走边录的：其中长时间断网时，所有方法都只能 stall。
