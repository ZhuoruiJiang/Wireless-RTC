"""Trace-driven replay of the RTC controller with adaptive inference schedulers.

SIMULATED RESULTS. Network delays come from recorded Wi-Fi traces; Kinetix physics
and the policy run locally in logical time (no sleeping, no real network). Outputs
are labelled as trace replay and must never be reported as live Wi-Fi rollouts.

The control loop mirrors ``client.live.run_live_episode``: chunks keep their
observation-tick origin, a response arriving at tick r for observation tick t is
used from index r-t, chunks with r-t >= H are discarded, and an exhausted buffer
executes the zero action while physics advances. Differences from the live loop:

* request timing is decided by a pluggable scheduler (fixed interval, buffer-
  triggered, or either plus a rescue request), and up to two requests may be in
  flight;
* a response is applied only if its guidance prefix was built from the chunk
  that is executing when it arrives; otherwise it is discarded as inconsistent;
* the response time of each request is taken from a recorded trace (see
  ``TraceNetwork``). Trace response times already include server inference.

Run:  python -m wireless_rtc.trace_replay --config configs/trace_replay.json --tag pilot
"""
import argparse
import bisect
import csv
import hashlib
import json
import math
from pathlib import Path
import time

from wireless_rtc.client.schedule import delay_steps
from wireless_rtc.prediction.rolling import make_predictor, quantile
from wireless_rtc.run_paths import add_output_arguments, resolve_output
from wireless_rtc.tasks import TASKS, task_checkpoint

INF = float("inf")
MAPPINGS = ("indexed", "outage")


def trace_file(spec):
    if isinstance(spec, dict):
        name = {"cadence20": "cadence.csv", "stream": "stream.csv"}[spec["source"]]
        return Path(spec["run"]) / name
    return Path(spec) / "trace.csv"


def load_trace(spec):
    """Return (start offsets in ms, response times in ms; inf for failures).

    `spec` is a midterm probe run directory (trace.csv), or a dict
    {"run": payload-sweep run, "source": "cadence20" | "stream"}:
      cadence20: the 20 ms-period blocks of the cadence phase, i.e. a serial client that
                 sends again as soon as the previous response returns; blocks are joined
                 end to end (the other cadence periods are left out).
      stream:    one request every 20 ms over two connections, never waiting (includes
                 the queueing that this load causes on a weak link).
    """
    if isinstance(spec, dict):
        return _load_sweep(Path(spec["run"]), spec["source"])
    run_dir = spec
    starts, rtts = [], []
    with (Path(run_dir) / "trace.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            starts.append(float(row["request_start_monotonic_ns"]) / 1e6)
            ok = row.get("status") == "ok" and row.get("actual_ms")
            rtts.append(float(row["actual_ms"]) if ok else INF)
    if not starts:
        raise ValueError(f"Empty trace: {run_dir}")
    t0 = starts[0]
    return [s - t0 for s in starts], rtts


def _load_sweep(run, source):
    starts, rtts = [], []
    if source == "cadence20":
        with (run / "cadence.csv").open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["period_ms"] == "20"]
        shift, last_block, block_start, previous_end = 0.0, None, 0.0, 0.0
        for row in rows:
            t = float(row["start_perf_ns"]) / 1e6
            if row["block"] != last_block:  # join blocks end to end
                last_block, block_start = row["block"], t
                shift = previous_end - block_start + 20.0
            rtt = float(row["actual_ms"]) if row["status"] == "ok" and row["actual_ms"] else INF
            starts.append(t + shift)
            rtts.append(rtt)
            previous_end = t + shift + (rtt if rtt < INF else 0)
    elif source == "stream":
        with (run / "stream.csv").open(newline="", encoding="utf-8") as f:
            rows = sorted((r for r in csv.DictReader(f) if not r["status"].startswith("skipped")),
                          key=lambda r: int(r["seq"]))
        for row in rows:
            starts.append(float(row["send_perf_ns"]) / 1e6)
            rtts.append(float(row["actual_ms"]) if row["status"] == "ok" and row["actual_ms"] else INF)
    else:
        raise ValueError(f"Unknown trace source {source}")
    if not starts:
        raise ValueError(f"Empty trace: {run} {source}")
    order = sorted(range(len(starts)), key=starts.__getitem__)
    t0 = starts[order[0]]
    return [starts[i] - t0 for i in order], [rtts[i] for i in order]


class TraceNetwork:
    """Response time of a request sent at a given controller tick.

    ``indexed``: each request takes the next trace sample in recorded order,
    starting at the episode's trace offset. Treats slow responses as
    per-request events (a request sent 20 ms later is unaffected).

    ``outage``: a request sent at time t, while trace sample i (start s_i,
    response time L_i) was outstanding, completes at max(t + base, s_i + L_i),
    where base is the trace's 10th-percentile response time. Treats slow
    responses as link outages that delay everything sent during them.

    The recorded probe sent one request at a time, so it cannot tell these
    apart; report both.
    """

    def __init__(self, starts, rtts, mode, offset_ms, control_ms):
        if mode not in MAPPINGS:
            raise ValueError(f"Unknown mapping {mode}; choose from {MAPPINGS}")
        self.starts, self.rtts, self.mode = starts, rtts, mode
        self.offset, self.control_ms = offset_ms, control_ms
        finite = sorted(r for r in rtts if r < INF)
        self.base = finite[len(finite) // 10]
        self.next_index = bisect.bisect_left(starts, offset_ms)

    def send(self, tick):
        """Return (arrival tick or None if never, response time in ms)."""
        now = self.offset + tick * self.control_ms
        if self.mode == "indexed":
            rtt = self.rtts[self.next_index % len(self.rtts)]
            self.next_index += 1
        else:
            i = max(0, bisect.bisect_right(self.starts, now) - 1)
            end = self.starts[i] + self.rtts[i]
            if end == INF:  # failed probe: outage until the next probe started
                end = self.starts[i + 1] if i + 1 < len(self.starts) else INF
            rtt = max(self.base, end - now)
        if rtt == INF:
            return None, INF
        return tick + delay_steps(rtt, self.control_ms), rtt


class FixedInterval:
    """Midterm behaviour: one request in flight, next one s_min ticks after the last."""

    def __init__(self, s_min):
        if type(s_min) is not int or s_min < 1:
            raise ValueError("s_min must be a positive integer")
        self.s_min = s_min

    def reset(self, horizon, control_ms):
        self.horizon, self.control_ms, self.last = horizon, control_ms, -10**9

    def interval(self, history):
        return self.s_min

    def should_send(self, tick, runway, live, history):
        return not live and tick >= self.last + self.interval(history)

    def sent(self, tick):
        self.last = tick


class BufferTriggered(FixedInterval):
    """Request earlier when the recent response-time tail threatens the buffer.

    The next request goes out when the actions left after it is answered would
    fall to `margin` ticks: interval = min(s_target, H - ceil(q-quantile of the
    last `window` response times / control_ms) - margin), at least one tick.
    """

    def __init__(self, s_target, quantile_level=0.9, margin=1, window=8):
        super().__init__(s_target)
        if not 0 <= quantile_level <= 1 or type(margin) is not int or margin < 0 or window < 1:
            raise ValueError("Invalid buffer-triggered scheduler settings")
        self.q, self.margin, self.window = quantile_level, margin, window

    def interval(self, history):
        if not history:
            return self.s_min
        tail = quantile(history[-self.window:], self.q)
        need = delay_steps(tail, self.control_ms) if tail < INF else self.horizon
        return max(1, min(self.s_min, self.horizon - need - self.margin))


class Rescue:
    """Wrap a scheduler: if the only outstanding request is `tau` ticks old (and,
    optionally, at most `runway_gate` actions remain), send one more request with
    the current observation. At most two applicable requests are in flight."""

    def __init__(self, base, tau, runway_gate=None):
        if type(tau) is not int or tau < 1:
            raise ValueError("tau must be a positive integer")
        self.base, self.tau, self.runway_gate = base, tau, runway_gate

    def reset(self, horizon, control_ms):
        self.base.reset(horizon, control_ms)

    def should_send(self, tick, runway, live, history):
        if self.base.should_send(tick, runway, live, history):
            return True
        return (len(live) == 1 and tick - live[0]["sent"] >= self.tau
                and (self.runway_gate is None or runway <= self.runway_gate))

    def sent(self, tick):
        self.base.sent(tick)


class Window:
    """Pipelined: do not wait for the previous response. Each tick, send the newest
    observation if fewer than `window` requests are outstanding. Responses are applied
    whenever they are newer than the executing chunk. (Upper-bound study: no rate
    control, and a response whose prefix was built on an older chunk is still applied
    and counted as `stale_prefix`.)"""
    pipelined = True

    def __init__(self, window):
        if type(window) is not int or window < 1:
            raise ValueError("window must be a positive integer")
        self.window = window

    def reset(self, horizon, control_ms):
        pass

    def should_send(self, tick, runway, live, history):
        return len(live) < self.window

    def sent(self, tick):
        pass


def make_scheduler(spec):
    spec = dict(spec)
    kind = spec.pop("kind")
    if kind == "window":
        return Window(**spec)
    if kind == "fixed":
        return FixedInterval(**spec)
    if kind == "buffer":
        return BufferTriggered(**spec)
    if kind == "rescue":
        return Rescue(make_scheduler(spec.pop("base")), **spec)
    raise ValueError(f"Unknown scheduler kind: {kind}")


def run_episode(policy, step, observation, state, initial_actions, network, scheduler,
                predictor, control_ms, max_steps, action_ranges=None, loss_timeout_ticks=None):
    """Replay one episode. `policy(observation, previous, d, end, tick)` returns a chunk;
    `step(state, action)` returns (observation, state, success, done)."""
    horizon, action_dim = len(initial_actions), len(initial_actions[0])
    zero = [0.] * action_dim
    loss_timeout_ticks = loss_timeout_ticks or 4 * horizon
    scheduler.reset(horizon, control_ms)
    chunk, origin = initial_actions, 0
    flights, history, jumps = [], [], []
    counts = dict(requests=0, switches=0, mismatched_switches=0, expired=0, inconsistent=0, lost=0,
                  fallback_ticks=0, stale_prefix=0, longest_fallback=0, age_sum=0, age_max=0)
    pipelined = getattr(scheduler, "pipelined", False)
    streak = 0
    previous_action, previous_empty, previous_origin = None, True, None
    solved, tick = False, 0
    while tick < max_steps:
        # 1. Deliver responses usable at this tick boundary.
        for flight in sorted((f for f in flights if f["arrival"] is not None and f["arrival"] <= tick),
                             key=lambda f: (f["arrival"], f["sent"])):
            flights.remove(flight)
            history.append(flight["rtt_ms"])
            predictor.update(flight["rtt_ms"])
            age = tick - flight["sent"]
            if pipelined:
                if flight["sent"] <= origin:
                    counts["inconsistent"] += 1  # older than the chunk already executing
                elif age >= horizon:
                    counts["expired"] += 1
                else:
                    counts["stale_prefix"] += flight["base"] != origin
                    chunk, origin = flight["actions"], flight["sent"]
                    counts["switches"] += 1
                    counts["mismatched_switches"] += age > flight["d"]
            elif flight["base"] != origin:
                counts["inconsistent"] += 1
            elif age >= horizon:
                counts["expired"] += 1
            else:
                chunk, origin = flight["actions"], flight["sent"]
                counts["switches"] += 1
                counts["mismatched_switches"] += age > flight["d"]
        for flight in [f for f in flights if f["arrival"] is None and tick - f["sent"] > loss_timeout_ticks]:
            flights.remove(flight)
            counts["lost"] += 1
        # 2. Scheduling decision. Only requests built on the executing chunk count.
        offset = tick - origin
        runway = max(0, horizon - offset)
        if pipelined:
            live, cap = flights, scheduler.window
        else:
            live, cap = [f for f in flights if f["base"] == origin], 2
        if len(live) < cap and scheduler.should_send(tick, runway, live, history):
            raw_d = delay_steps(predictor.predict(), control_ms)
            previous = chunk[offset:] + [zero] * (horizon - runway) if runway else [zero] * horizon
            d = min(raw_d, runway)
            actions = policy(observation, previous, d, runway, tick)
            arrival, rtt = network.send(tick)
            flights.append(dict(sent=tick, base=origin, arrival=arrival, rtt_ms=rtt, d=d, actions=actions))
            counts["requests"] += 1
            scheduler.sent(tick)
        # 3. Execute one action.
        empty = not 0 <= offset < horizon
        action = zero if empty else list(chunk[offset])
        switched = (previous_action is not None and not previous_empty and not empty
                    and previous_origin != origin)
        if switched and action_ranges is not None:
            parts = [(a - b) / span for a, b, span in zip(action, previous_action, action_ranges) if span > 0]
            if parts:
                jumps.append(math.sqrt(sum(x * x for x in parts)))
        observation, state, success, done = step(state, action)
        solved = solved or success
        counts["fallback_ticks"] += int(empty)
        streak = streak + 1 if empty else 0
        counts["longest_fallback"] = max(counts["longest_fallback"], streak)
        if not empty:  # age of the observation behind the executed action, in ticks
            counts["age_sum"] += offset
            counts["age_max"] = max(counts["age_max"], offset)
        previous_action, previous_empty, previous_origin = action, empty, origin
        tick += 1
        if done:
            break
    return dict(success=bool(solved), steps=tick, jumps=jumps, **counts)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episode_offsets(starts, episodes, episode_ms, stride_ms):
    span = starts[-1] - episode_ms
    if span <= 0:
        raise ValueError("Trace is shorter than one episode")
    return [(e * stride_ms) % span for e in range(episodes)]


def validate_config(config):
    for key in ["traces", "tasks", "checkpoint_dir", "seed", "episodes", "control_ms",
                "mappings", "predictor", "schedulers"]:
        if key not in config:
            raise ValueError(f"Missing config key: {key}")
    if any(task not in TASKS for task in config["tasks"]):
        raise ValueError("Unknown task in config")
    if any(m not in MAPPINGS for m in config["mappings"]):
        raise ValueError(f"mappings must be drawn from {MAPPINGS}")
    if type(config["episodes"]) is not int or config["episodes"] < 1:
        raise ValueError("episodes must be a positive integer")
    make_predictor(config["predictor"])
    for spec in config["schedulers"].values():
        make_scheduler(spec)


def summarize(rows, task_names):
    """Per condition and task, then equal-weight average over tasks."""
    groups = {}
    for row in rows:
        groups.setdefault((row["trace"], row["mapping"], row["scheduler"], row["task"]), []).append(row)
    per_task = []
    for (trace, mapping, scheduler, task), items in sorted(groups.items()):
        ticks = sum(r["steps"] for r in items)
        switches = sum(r["switches"] for r in items)
        jumps = sorted(j for r in items for j in r["jumps"])
        per_task.append(dict(
            trace=trace, mapping=mapping, scheduler=scheduler, task=task, episodes=len(items),
            successes=sum(r["success"] for r in items),
            solve_rate=sum(r["success"] for r in items) / len(items),
            fallback_pct=100 * sum(r["fallback_ticks"] for r in items) / ticks,
            requests_per_s=sum(r["requests"] for r in items) / (ticks * r_tick_s(items)),
            switches_per_s=switches / (ticks * r_tick_s(items)),
            mismatched_switch_pct=100 * sum(r["mismatched_switches"] for r in items) / max(1, switches),
            expired=sum(r["expired"] for r in items), inconsistent=sum(r["inconsistent"] for r in items),
            lost=sum(r["lost"] for r in items),
            jump_p95=jumps[min(len(jumps) - 1, int(0.95 * len(jumps)))] if jumps else None,
            **_tail_metrics(items)))
    overall = {}
    for row in per_task:
        overall.setdefault((row["trace"], row["mapping"], row["scheduler"]), []).append(row)
    combined = []
    for (trace, mapping, scheduler), items in sorted(overall.items()):
        if sorted(r["task"] for r in items) != sorted(task_names):
            continue
        mean = lambda key: sum(r[key] for r in items if r[key] is not None) / len(items)
        combined.append(dict(trace=trace, mapping=mapping, scheduler=scheduler, tasks=len(items),
                             mean_solve_rate=mean("solve_rate"), mean_fallback_pct=mean("fallback_pct"),
                             mean_requests_per_s=mean("requests_per_s"),
                             mean_mismatched_switch_pct=mean("mismatched_switch_pct"),
                             mean_jump_p95=mean("jump_p95"),
                             **{f"mean_{k}": mean(k) for k in TAIL_KEYS if all(r.get(k) is not None for r in items)}))
    return per_task, combined


TAIL_KEYS = ("episodes_with_fallback_pct", "longest_fallback_p95_ticks", "longest_fallback_max_ticks",
             "mean_age_ticks", "stale_prefix_pct")


def _tail_metrics(items):
    """Worst-case view: how often and how long the robot runs without actions, and how
    old the observation behind executed actions is. Missing for older runs."""
    if any(r.get("longest_fallback") in (None, "") for r in items):
        return {}
    longest = sorted(int(r["longest_fallback"]) for r in items)
    executed = sum(r["steps"] - r["fallback_ticks"] for r in items)
    switches = sum(r["switches"] for r in items)
    return dict(episodes_with_fallback_pct=100 * sum(r["fallback_ticks"] > 0 for r in items) / len(items),
                longest_fallback_p95_ticks=longest[min(len(longest) - 1, int(0.95 * len(longest)))],
                longest_fallback_max_ticks=longest[-1],
                mean_age_ticks=sum(int(r["age_sum"]) for r in items) / max(1, executed),
                stale_prefix_pct=100 * sum(int(r["stale_prefix"]) for r in items) / max(1, switches))


def r_tick_s(items):
    return items[0]["control_ms"] / 1000


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(run_dir):
    """Completed episode rows of a replay run (conditions are saved only when finished)."""
    path = Path(run_dir) / "episodes.csv"
    if not path.exists():
        return []
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row = {k: (int(v) if k in INT_FIELDS and v != "" else v) for k, v in row.items()}
            row["success"] = row["success"] == "True"
            row["trace_offset_ms"] = float(row["trace_offset_ms"])
            row["jumps"] = json.loads(row.pop("jumps_json", None) or "[]")
            rows.append(row)
    return rows


INT_FIELDS = ("episode", "seed", "steps", "requests", "switches", "mismatched_switches", "expired",
              "inconsistent", "lost", "fallback_ticks", "control_ms", "stale_prefix", "longest_fallback",
              "age_sum", "age_max")


def run(config, config_path, output, resume=False):
    validate_config(config)
    from wireless_rtc.simulation.kinetix import KinetixPolicy
    base = (Path(config_path).parent / config.get("base_dir", ".")).resolve()
    output = Path(output)
    traces = {name: (dict(spec, run=str(base / spec["run"])) if isinstance(spec, dict) else base / spec)
              for name, spec in config["traces"].items()}
    loaded = {name: load_trace(spec) for name, spec in traces.items()}
    trace_info = {name: dict(run=str(spec["run"] if isinstance(spec, dict) else spec),
                             source=spec["source"] if isinstance(spec, dict) else "probe",
                             trace_sha256=_sha256(trace_file(spec)), requests=len(loaded[name][0]))
                  for name, spec in traces.items()}
    if resume:
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if manifest["config"] != config or manifest["traces"] != trace_info:
            raise ValueError("Resume needs the identical configuration and trace files")
        manifest.setdefault("resumed", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
        manifest.update(status="running", error=None)
        rows = read_rows(output)
    else:
        output.mkdir(parents=True, exist_ok=False)
        manifest = dict(kind="trace_replay_simulated",
                        label="SIMULATED trace replay (logical time, local policy); not a live Wi-Fi rollout",
                        config=config, status="running", traces=trace_info)
        rows = []
    save = lambda: (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save()
    control_ms = config["control_ms"]
    started = time.time()
    try:
        for task in config["tasks"]:
            checkpoint = task_checkpoint(base / config["checkpoint_dir"], task)
            backend = KinetixPolicy(str(checkpoint), TASKS[task], config["seed"])
            jax, jnp, np = backend.jax, backend.jnp, backend.np
            space = backend.env.action_space(backend.params)
            action_ranges = np.asarray(space.high - space.low).tolist()
            max_steps = int(backend.params.max_timesteps)
            manifest.setdefault("tasks", {})[task] = dict(checkpoint_sha256=backend.checkpoint_sha256,
                                                         horizon=backend.horizon, max_steps=max_steps,
                                                         action_ranges=action_ranges)
            save()

            def policy(observation, previous, d, end, tick):
                response = backend.infer(dict(observation=observation, previous_actions=previous,
                                              predicted_steps=d, overlap_steps=end, observation_tick=tick,
                                              method="wireless_rtc"))
                return response["actions"]

            for trace_name, (starts, rtts) in loaded.items():
                offsets = episode_offsets(starts, config["episodes"], max_steps * control_ms,
                                          config.get("offset_stride_s", 7.919) * 1000)
                for mapping in config["mappings"]:
                    for scheduler_name, spec in config["schedulers"].items():
                        condition = (task, trace_name, mapping, scheduler_name)
                        if sum((r["task"], r["trace"], r["mapping"], r["scheduler"]) == condition
                               for r in rows) >= config["episodes"]:
                            continue  # finished before a resume
                        for episode in range(config["episodes"]):
                            seed = (config["seed"] + episode) % 2**32
                            key = jax.random.key(seed)
                            obs, state = backend.reset(key)
                            initial = backend.initialize(dict(observation=np.asarray(obs).tolist(), seed=seed))
                            env_key = jax.random.fold_in(key, 1)

                            def step(state, action):
                                nonlocal env_key
                                env_key, step_key = jax.random.split(env_key)
                                obs, state, reward, done, info = backend.step(step_key, state, jnp.asarray(action))
                                return (np.asarray(obs).tolist(), state,
                                        bool(info.get("success", reward > 0)), bool(done))

                            result = run_episode(
                                policy, step, np.asarray(obs).tolist(), state, initial["actions"],
                                TraceNetwork(starts, rtts, mapping, offsets[episode], control_ms),
                                make_scheduler(spec), make_predictor(config["predictor"]),
                                control_ms, max_steps, action_ranges)
                            rows.append(dict(task=task, trace=trace_name, mapping=mapping,
                                             scheduler=scheduler_name, episode=episode, seed=seed,
                                             trace_offset_ms=offsets[episode], control_ms=control_ms, **result))
                        done = [r for r in rows if (r["task"], r["trace"], r["mapping"], r["scheduler"])
                                == (task, trace_name, mapping, scheduler_name)]
                        print(f"[{time.time()-started:7.0f}s] {task} {trace_name} {mapping} {scheduler_name}: "
                              f"solve {sum(r['success'] for r in done)}/{len(done)}, "
                              f"fallback {100*sum(r['fallback_ticks'] for r in done)/sum(r['steps'] for r in done):.2f}%",
                              flush=True)
                        write_csv(output / "episodes.csv",
                                  [{**{k: v for k, v in r.items() if k != "jumps"},
                                    "jumps_json": json.dumps([round(j, 6) for j in r["jumps"]])} for r in rows])
        per_task, combined = summarize(rows, config["tasks"])
        write_csv(output / "task_summary.csv", per_task)
        write_csv(output / "summary.csv", combined)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                        error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["elapsed_s"] = time.time() - started
        save()
    return combined


def merge(run_dirs, output):
    """Summarize several completed replay runs (e.g. one process per task) together."""
    rows, tasks = [], []
    for run_dir in run_dirs:
        manifest = json.loads((Path(run_dir) / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "completed":
            raise ValueError(f"Run is not completed: {run_dir}")
        tasks += [t for t in manifest["config"]["tasks"] if t not in tasks]
        rows += read_rows(run_dir)
    per_task, combined = summarize(rows, tasks)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "task_summary.csv", per_task)
    write_csv(output / "summary.csv", combined)
    (output / "manifest.json").write_text(json.dumps(dict(
        kind="trace_replay_simulated_merge", label="SIMULATED trace replay; not live Wi-Fi",
        runs=[str(Path(d)) for d in run_dirs]), indent=2), encoding="utf-8")
    return combined


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", help="Replay configuration (required unless --merge)")
    parser.add_argument("--episodes", type=int, help="Override the configured episode count")
    parser.add_argument("--tasks", nargs="+", help="Run only these configured tasks")
    parser.add_argument("--mappings", nargs="+", choices=MAPPINGS, help="Run only these delay mappings")
    parser.add_argument("--traces", nargs="+", help="Run only these configured traces")
    parser.add_argument("--merge", nargs="+", metavar="RUN_DIR", help="Summarize completed runs together")
    parser.add_argument("--resume", metavar="RUN_DIR",
                        help="Continue an interrupted run in place (with the same --config); "
                             "finished conditions are kept, unfinished ones rerun from their first episode")
    add_output_arguments(parser)
    args = parser.parse_args(argv)
    args.command = "trace-replay"
    if args.resume:
        if not args.config:
            parser.error("--resume needs the --config the run was started with (for base_dir)")
        config = json.loads((Path(args.resume) / "manifest.json").read_text(encoding="utf-8"))["config"]
        print(f"Resuming: {args.resume}", flush=True)
        for row in run(config, args.config, args.resume, resume=True):
            print(json.dumps(row), flush=True)
        return
    output = resolve_output(args)
    print(f"Output: {output}", flush=True)
    if args.merge:
        for row in merge(args.merge, output):
            print(json.dumps(row), flush=True)
        return
    if not args.config:
        parser.error("--config is required unless --merge is given")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.episodes is not None:
        config["episodes"] = args.episodes
    if args.tasks:
        if any(t not in config["tasks"] for t in args.tasks):
            parser.error("--tasks must be a subset of the configured tasks")
        config["tasks"] = args.tasks
    if args.mappings:
        config["mappings"] = args.mappings
    if args.traces:
        if any(t not in config["traces"] for t in args.traces):
            parser.error("--traces must name configured traces")
        config["traces"] = {t: config["traces"][t] for t in args.traces}
    print(f"Output: {output}", flush=True)
    for row in run(config, args.config, output):
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
