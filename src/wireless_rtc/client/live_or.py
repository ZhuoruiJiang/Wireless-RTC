"""Live SEQ vs OR rollouts: Kinetix physics on this machine, policy on a remote server.

One TCP connection (OR = one ordered stream). Server: wireless_rtc.server.pipelined
(single inference slot, busy-reject, no queue).
  SEQ: at most one request in flight; next one >= s_min ticks after the previous.
  OR:  one request every s_min ticks, never waits for replies.
Adoption ("newest"): a reply replaces the action buffer if its observation is newer
than the adopted one and it has not expired (age < horizon). Each trial runs both
methods from the same seed (same initial state and policy RNG); the order alternates.

    python -m wireless_rtc.client.live_or --host 45.56.67.233 --condition strong
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import socket
import statistics
import threading
import time

from wireless_rtc.client.schedule import delay_steps
from wireless_rtc.protocol.messages import receive_message, send_message
from wireless_rtc.tasks import TASKS

DEFAULT_TASKS = ["grasp_easy", "chain_lander", "hard_lunar_lander", "mjc_half_cheetah"]
EPISODE_FIELDS = ["condition", "task", "trial", "method", "seed", "success", "steps", "stall_ticks",
                  "exec_age_mean_ticks", "requests", "replies", "busy", "adopted", "unanswered",
                  "rtt_p50_ms", "rtt_p95_ms", "inference_p50_ms", "reconnects", "overrun_ticks",
                  "start_wall_ns", "error"]
REQUEST_FIELDS = ["condition", "task", "trial", "method", "request_id", "obs_tick", "sent_wall_ns",
                  "predicted_steps", "overlap_steps", "status", "reply_tick", "rtt_ms", "age_ticks",
                  "outcome", "inference_ms", "server_recv_ns", "server_reply_ns"]


class PipeClient:
    """Pipelined requests on one TCP connection; a sender thread so the control loop
    never blocks on a full socket buffer, and a reader thread that timestamps replies."""

    def __init__(self, host, port, timeout=10.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.inbox = queue.Queue()
        self.counter = 0
        self.reconnects = 0
        self.lock = threading.Lock()
        self.alive = False
        self._connecting = False
        self._connect()

    def _connect(self):
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(None)
        self.sock = sock
        self.rfile, self.wfile = sock.makefile("rb"), sock.makefile("wb")
        self.outbox = queue.Queue()
        self.alive = True
        generation = object()
        self.generation = generation
        threading.Thread(target=self._reader, args=(self.rfile, generation), daemon=True).start()
        threading.Thread(target=self._sender, args=(self.wfile, self.outbox, generation), daemon=True).start()

    def _dead(self, generation):
        if self.generation is generation:
            self.alive = False

    def _reader(self, rfile, generation):
        while True:
            try:
                message = receive_message(rfile)
            except (EOFError, OSError, ValueError):
                self._dead(generation)
                return
            message["_recv"] = time.perf_counter()
            self.inbox.put(message)

    def _sender(self, wfile, outbox, generation):
        while True:
            message = outbox.get()
            if message is None:
                return
            try:
                send_message(wfile, message)
            except (OSError, ValueError):
                self._dead(generation)
                return

    def send(self, operation, **fields):
        with self.lock:
            request_id = self.counter
            self.counter += 1
        self.outbox.put(dict(request_id=request_id, operation=operation, **fields))
        return request_id

    def call(self, operation, timeout=60.0, **fields):
        """Blocking control request; replies to anything else are discarded."""
        if not self.alive:
            self.reconnect_blocking()
        request_id = self.send(operation, **fields)
        deadline = time.perf_counter() + timeout
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError(f"{operation} timed out")
            try:
                message = self.inbox.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                if not self.alive:
                    raise ConnectionError("connection lost")
                continue
            if message.get("request_id") == request_id:
                if message.get("status") != "ok":
                    raise ValueError(message.get("error", "server error"))
                return message

    def reconnect_blocking(self):
        self.close()
        while True:
            try:
                self._connect()
                self.reconnects += 1
                return
            except OSError:
                time.sleep(1.0)

    def reconnect_async(self):
        """Called from the control loop when the connection died; never blocks it."""
        if self._connecting:
            return
        self._connecting = True

        def run():
            try:
                self.close()
                self._connect()
                self.reconnects += 1
            except OSError:
                pass
            finally:
                self._connecting = False
        threading.Thread(target=run, daemon=True).start()

    def cancel(self, request_ids):
        """TCP cannot cancel a request already written to the byte stream."""

    def close(self):
        self.alive = False
        self.generation = None
        try:
            self.outbox.put(None)
        except AttributeError:
            pass
        for closer in (lambda: self.sock.shutdown(socket.SHUT_RDWR), self.sock.close):
            try:
                closer()
            except (OSError, AttributeError):
                pass


class QuicPipeClient:
    """Same interface as PipeClient, over QUIC (server: wireless_rtc.server.quic_policy).
    Requests with shared=True go on one ordered stream (OR-QUIC); others each get their
    own bidirectional stream (FIS, control calls). cancel() resets the request stream and
    asks the server to stop sending (RESET_STREAM + STOP_SENDING). Reconnects by itself."""

    CANCELLED = 0x11

    def __init__(self, host, port, timeout=10.0):
        self.host, self.port = host, port
        self.inbox = queue.Queue()
        self.counter = 0
        self.reconnects = -1
        self.lock = threading.Lock()
        self.alive = False
        self.closing = False
        self.connected = threading.Event()
        self.by_stream, self.by_request = {}, {}
        threading.Thread(target=self._thread, daemon=True).start()
        if not self.connected.wait(timeout):
            raise ConnectionError("QUIC connection failed")

    def _thread(self):
        from wireless_rtc.isr.live_quic import run_precise
        run_precise(self._main())

    async def _main(self):
        import asyncio
        import ssl
        from aioquic.asyncio import QuicConnectionProtocol, connect
        from aioquic.quic.configuration import QuicConfiguration
        from aioquic.quic.events import StreamDataReceived, StreamReset
        from wireless_rtc.server.quic_policy import ALPN
        client = self

        class Protocol(QuicConnectionProtocol):
            buffers = None

            def quic_event_received(self, event):
                if self.buffers is None:
                    self.buffers = {}
                if isinstance(event, StreamDataReceived):
                    buffer = self.buffers.get(event.stream_id, b"") + event.data
                    *lines, rest = buffer.split(b"\n")
                    self.buffers[event.stream_id] = rest
                    for line in lines:
                        if line.strip():
                            message = json.loads(line)
                            message["_recv"] = time.perf_counter()
                            client.inbox.put(message)
                elif isinstance(event, StreamReset):
                    known = client.by_stream.get(event.stream_id)
                    if known is not None:
                        client.inbox.put(dict(request_id=known[0], episode_key=known[1], status="cancelled",
                                              _recv=time.perf_counter()))

        self.loop = asyncio.get_running_loop()
        while not self.closing:
            config = QuicConfiguration(is_client=True, alpn_protocols=[ALPN], verify_mode=ssl.CERT_NONE,
                                       idle_timeout=15.0, server_name="wireless-rtc-live",
                                       max_stream_data=4 * 1024 * 1024, max_data=64 * 1024 * 1024)
            try:
                async with connect(self.host, self.port, configuration=config, create_protocol=Protocol,
                                   wait_connected=True) as proto:
                    self.proto, self.shared = proto, None
                    self.reconnects += 1
                    self.alive = True
                    self.connected.set()
                    await proto.wait_closed()
            except Exception:
                await asyncio.sleep(0.5)
            self.alive = False

    def _send(self, message):
        if not self.alive:
            return
        quic = self.proto._quic
        shared = message.get("shared") and message.get("operation") == "infer"
        if shared:
            if self.shared is None:
                self.shared = quic.get_next_available_stream_id()
            stream_id = self.shared
        else:
            stream_id = quic.get_next_available_stream_id()
            self.by_stream[stream_id] = (message["request_id"], message.get("episode_key"))
            self.by_request[message["request_id"]] = stream_id
        quic.send_stream_data(stream_id, (json.dumps(message) + "\n").encode(), end_stream=not shared)
        self.proto.transmit()

    def send(self, operation, **fields):
        with self.lock:
            request_id = self.counter
            self.counter += 1
        self.loop.call_soon_threadsafe(self._send, dict(request_id=request_id, operation=operation, **fields))
        return request_id

    def _cancel(self, request_ids):
        if not self.alive:
            return
        quic = self.proto._quic
        for request_id in request_ids:
            stream_id = self.by_request.pop(request_id, None)
            if stream_id is None:
                continue
            self.by_stream.pop(stream_id, None)
            for op in (quic.reset_stream, quic.stop_stream):
                try:
                    op(stream_id, self.CANCELLED)
                except Exception:
                    pass
        self.proto.transmit()

    def cancel(self, request_ids):
        if request_ids:
            self.loop.call_soon_threadsafe(self._cancel, list(request_ids))

    call = PipeClient.call

    def reconnect_async(self):
        """Reconnection is automatic."""

    def reconnect_blocking(self):
        deadline = time.perf_counter() + 60
        while not self.alive and time.perf_counter() < deadline:
            time.sleep(0.2)

    def close(self):
        self.closing = True
        if self.alive:
            self.loop.call_soon_threadsafe(self.proto.close)


class MedianPredictor:
    """Rolling median of completed round trips (ms)."""

    def __init__(self, window=20, initial_ms=60.0):
        self.samples, self.window, self.initial = [], window, initial_ms

    def update(self, ms):
        self.samples.append(ms)
        del self.samples[:-self.window]

    def predict(self):
        return statistics.median(self.samples) if self.samples else self.initial


def run_episode(client, sim, task, trial, method, seed, horizon, s_min, control_ms, condition,
                max_steps, predictor_state):
    jax, jnp, np = sim.jax, sim.jnp, sim.np
    key = jax.random.key(seed)
    obs, state = sim.reset(key)
    jax.block_until_ready(sim.step(key, state, jnp.zeros(sim.action_dim)))
    initial = client.call("initialize", task=task, observation=np.asarray(obs).tolist(), seed=seed)
    actions, origin, adopted_obs = initial["actions"], 0, 0
    env_key = jax.random.fold_in(key, 1)
    episode_key = f"{condition}:{task}:{trial}:{method}:{time.time_ns()}"
    predictor = predictor_state
    inflight, rows = {}, []
    tick = stall = overrun = 0
    exec_ages = []
    waiting = False
    next_send = 0
    success = False
    rtts, inferences = [], []
    busy = adopted = replies = 0
    reconnects_before = client.reconnects
    start_wall = time.time_ns()
    observation = np.asarray(obs).tolist()

    fis = method == "fis"

    def cancel(rows_to_cancel, outcome):
        client.cancel([r["request_id"] for r in rows_to_cancel])
        for r in rows_to_cancel:
            inflight.pop(r["request_id"], None)
            r.pop("_sent", None)
            r.update(status="cancelled", outcome=outcome)
            rows.append(r)

    def handle(message, now_tick):
        nonlocal actions, origin, adopted_obs, waiting, busy, adopted, replies
        if message.get("episode_key") != episode_key:
            return
        row = inflight.pop(message.get("request_id"), None)
        if row is None:
            return
        rtt = (message["_recv"] - row.pop("_sent")) * 1000
        row.update(status=message.get("status"), reply_tick=now_tick, rtt_ms=rtt,
                   server_recv_ns=message.get("server_recv_ns"), server_reply_ns=message.get("server_reply_ns"))
        if method == "seq":
            waiting = False
        replies += 1
        if row["status"] == "cancelled":       # FIS: server skipped a stale request
            row["outcome"] = "server_skipped"
        elif row["status"] == "busy":
            busy += 1
            row["outcome"] = "busy"
        elif row["status"] != "ok":
            row["outcome"] = "error"
        else:
            predictor.update(rtt)
            rtts.append(rtt)
            inferences.append(message.get("inference_ms"))
            row["inference_ms"] = message.get("inference_ms")
            age = now_tick - row["obs_tick"]
            row["age_ticks"] = age
            if age >= horizon:
                row["outcome"] = "expired"
            elif row["obs_tick"] <= adopted_obs:
                row["outcome"] = "superseded"
            else:
                actions, origin, adopted_obs = message["actions"], row["obs_tick"], row["obs_tick"]
                row["outcome"] = "adopted"
                adopted += 1
                if fis:   # older requests can no longer be adopted: cancel their streams
                    cancel([r for r in inflight.values() if r["obs_tick"] < adopted_obs], "cancelled_superseded")
        rows.append(row)

    while tick < max_steps:
        boundary = time.perf_counter()
        while True:
            try:
                handle(client.inbox.get_nowait(), tick)
            except queue.Empty:
                break
        if not client.alive:
            if method == "seq":
                waiting = False
            client.reconnect_async()
        if fis:
            cancel([r for r in inflight.values() if tick - r["obs_tick"] >= horizon], "cancelled_expired")
        want = (tick % s_min == 0) if method != "seq" else (not waiting and tick >= next_send)
        if want and client.alive:
            offset = tick - origin
            valid = max(0, horizon - offset)
            previous = actions[offset:] + [[0.0] * sim.action_dim for _ in range(horizon - valid)]
            d = min(delay_steps(predictor.predict(), control_ms), valid)
            request_id = client.send("infer", task=task, observation=observation, previous_actions=previous,
                                     predicted_steps=d, overlap_steps=valid, observation_tick=tick,
                                     method="wireless_rtc", episode_key=episode_key,
                                     shared=not fis, fis=fis)
            inflight[request_id] = dict(condition=condition, task=task, trial=trial, method=method,
                                        request_id=request_id, obs_tick=tick, sent_wall_ns=time.time_ns(),
                                        predicted_steps=d, overlap_steps=valid, _sent=time.perf_counter())
            waiting, next_send = True, tick + s_min
        offset = tick - origin
        if 0 <= offset < horizon:
            action = actions[offset]
            exec_ages.append(offset)
        else:
            action = [0.0] * sim.action_dim
            stall += 1
        env_key, step_key = jax.random.split(env_key)
        obs, state, reward, done, info = sim.step(step_key, state, jnp.asarray(action))
        observation = np.asarray(obs).tolist()
        success = success or bool(info.get("success", reward > 0))
        tick += 1
        if bool(done):
            break
        late = time.perf_counter() - boundary - control_ms / 1000
        if late > 0:
            overrun += 1
        else:
            time.sleep(-late)
    for row in inflight.values():
        row.pop("_sent", None)
        row.update(status="unanswered", outcome="unanswered")
        rows.append(row)
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else None
    episode = dict(condition=condition, task=task, trial=trial, method=method, seed=seed, success=success,
                   steps=tick, stall_ticks=stall,
                   exec_age_mean_ticks=sum(exec_ages) / len(exec_ages) if exec_ages else None,
                   requests=len(rows), replies=replies, busy=busy, adopted=adopted,
                   unanswered=len(inflight), rtt_p50_ms=q(rtts, .5), rtt_p95_ms=q(rtts, .95),
                   inference_p50_ms=q([x for x in inferences if x is not None], .5),
                   reconnects=client.reconnects - reconnects_before, overrun_ticks=overrun,
                   start_wall_ns=start_wall, error="")
    return episode, sorted(rows, key=lambda r: r["request_id"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="45.56.67.233")
    p.add_argument("--port", type=int, help="default 8766 (tcp) or 4434 (quic)")
    p.add_argument("--transport", choices=["tcp", "quic"], default="tcp",
                   help="tcp: methods seq/or; quic: methods or/fis (OR on one QUIC stream)")
    p.add_argument("--condition", required=True, help="label: strong, walking, delay30, loss3, burst20, ...")
    p.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--first-trial", type=int, default=0)
    p.add_argument("--methods", nargs="+", choices=["seq", "or", "fis"])
    p.add_argument("--s-min", type=int, default=1)
    p.add_argument("--control-ms", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--output-root", help="default runs/live-or (tcp) or runs/live-quic (quic)")
    p.add_argument("--wifi", action="store_true", help="sample netsh wlan once per second (Windows)")
    args = p.parse_args(argv)
    if args.port is None:
        args.port = 8766 if args.transport == "tcp" else 4434
    if args.methods is None:
        args.methods = ["seq", "or"] if args.transport == "tcp" else ["or", "fis"]
    if args.output_root is None:
        args.output_root = "runs/live-or" if args.transport == "tcp" else "runs/live-quic"
    if args.transport == "tcp" and "fis" in args.methods:
        p.error("fis needs --transport quic")
    for t in args.tasks:
        if t not in TASKS:
            p.error(f"unknown task {t}")

    from wireless_rtc.simulation.kinetix import KinetixSimulator
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = Path(args.output_root) / args.condition / f"{args.condition}-{stamp}"
    out.mkdir(parents=True)
    manifest = dict(kind="live_seq_or", created_utc=stamp, args=vars(args),
                    transport=("one TCP connection (OR = single ordered stream)" if args.transport == "tcp" else
                               "one QUIC connection: OR on one shared stream; FIS one stream per request, "
                               "superseded/expired requests cancelled, server skips stale requests")
                              + "; server: single inference slot, busy-reject, no queue", adoption="newest unexpired reply",
                    predictor="rolling median of last 20 round trips, initial 60 ms",
                    pairing="each trial runs every method from the same seed; order alternates by trial",
                    status="running")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    sampler = None
    if args.wifi:
        from wireless_rtc.network.wifi import WifiSampler
        sampler = WifiSampler(out / "wifi.csv")
        sampler.__enter__()
    client = (PipeClient if args.transport == "tcp" else QuicPipeClient)(args.host, args.port)
    totals = {m: [0, 0] for m in args.methods}
    try:
        with open(out / "episodes.csv", "w", newline="") as ef, open(out / "requests.csv", "w", newline="") as rf:
            ew, rw = csv.DictWriter(ef, EPISODE_FIELDS), csv.DictWriter(rf, REQUEST_FIELDS)
            ew.writeheader(); rw.writeheader()
            for task in args.tasks:
                sim = KinetixSimulator(TASKS[task], args.seed)
                selected = client.call("select_task", task=task, timeout=300)
                if selected.get("level_sha256") != sim.level_sha256:
                    raise ValueError(f"server level mismatch for {task}")
                horizon = selected["horizon"]
                predictors = {m: MedianPredictor() for m in args.methods}
                for trial in range(args.first_trial, args.first_trial + args.trials):
                    order = args.methods if trial % 2 == 0 else list(reversed(args.methods))
                    for method in order:
                        try:
                            episode, rows = run_episode(client, sim, task, trial, method, args.seed + trial, horizon,
                                                        args.s_min, args.control_ms, args.condition,
                                                        int(sim.params.max_timesteps), predictors[method])
                        except (ConnectionError, TimeoutError, OSError) as exc:
                            print(f"{task} trial {trial} {method}: {exc}; reconnecting and retrying", flush=True)
                            client.reconnect_blocking()
                            episode, rows = run_episode(client, sim, task, trial, method, args.seed + trial, horizon,
                                                        args.s_min, args.control_ms, args.condition,
                                                        int(sim.params.max_timesteps), predictors[method])
                        ew.writerow(episode); ef.flush()
                        rw.writerows(rows); rf.flush()
                        totals[method][0] += episode["success"]; totals[method][1] += 1
                        print(f"{task:18s} trial {trial:3d} {method:3s} success={int(episode['success'])} "
                              f"stall={episode['stall_ticks']:3d}/{episode['steps']} rtt_p50={episode['rtt_p50_ms'] or 0:6.1f} "
                              f"busy={episode['busy']:3d} | " +
                              "  ".join(f"{m} {s}/{n}" for m, (s, n) in totals.items()), flush=True)
        manifest["status"] = "completed"
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        raise
    except Exception as exc:
        manifest.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["totals"] = {m: dict(successes=s, episodes=n) for m, (s, n) in totals.items()}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        client.close()
        if sampler is not None:
            sampler.__exit__(None, None, None)
        print(f"output: {out}", flush=True)


if __name__ == "__main__":
    main()
