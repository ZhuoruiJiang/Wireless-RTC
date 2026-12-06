"""QUIC policy server for live OR-over-QUIC vs FIS rollouts.

Framing: one JSON object per line. The client chooses the stream:
  shared stream  (OR-QUIC): every request and reply on one ordered stream.
  own stream     (FIS):     one bidirectional stream per request; the reply ends it.
Single inference slot, busy-reject, no queue (same as server.pipelined).
FIS requests (field "fis": true) whose observation tick is not newer than the newest
FIS request already seen on the connection are skipped: the stream is reset.
"""
import asyncio
import json
import threading
import time

from aioquic.asyncio import QuicConnectionProtocol, serve
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.events import ProtocolNegotiated, StreamDataReceived, StreamReset

ALPN = "wrtc-live"
STALE, CANCELLED = 0x10, 0x11


def make_protocol(policy, policy_lock, slot):
    class Protocol(QuicConnectionProtocol):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.buffers, self.newest_fis, self.dead = {}, -1, set()

        def quic_event_received(self, event):
            if isinstance(event, StreamDataReceived):
                buffer = self.buffers.get(event.stream_id, b"") + event.data
                *lines, rest = buffer.split(b"\n")
                self.buffers[event.stream_id] = rest
                for line in lines:
                    if line.strip():
                        self.handle(event.stream_id, json.loads(line), time.time_ns())
            elif isinstance(event, StreamReset):
                self.dead.add(event.stream_id)       # client cancelled: never answer it

        def reply(self, stream_id, message, end):
            if stream_id in self.dead:
                return
            try:
                self._quic.send_stream_data(stream_id, (json.dumps(message) + "\n").encode(), end_stream=end)
            except Exception:
                pass
            self.transmit()

        def reset(self, stream_id, code):
            try:
                self._quic.reset_stream(stream_id, code)
                self._quic.stop_stream(stream_id, code)
            except Exception:
                pass
            self.transmit()

        def handle(self, stream_id, request, received_ns):
            loop = asyncio.get_event_loop()
            shared = bool(request.get("shared"))
            base = dict(request_id=request.get("request_id"), episode_key=request.get("episode_key"),
                        server_recv_ns=received_ns)
            operation = request.get("operation")
            if operation == "infer":
                if request.get("fis"):
                    if request["observation_tick"] <= self.newest_fis and request.get("episode_key") == getattr(self, "fis_key", None):
                        self.reset(stream_id, STALE)
                        return
                    self.newest_fis, self.fis_key = request["observation_tick"], request.get("episode_key")
                if not slot.acquire(blocking=False):
                    self.reply(stream_id, dict(base, status="busy", server_reply_ns=time.time_ns()), not shared)
                    return

                def work():
                    start = time.perf_counter()
                    try:
                        with policy_lock:
                            result = dict(base, status="ok", **policy.infer(request))
                    except (ValueError, KeyError, TypeError) as exc:
                        result = dict(base, status="error", error=str(exc))
                    finally:
                        slot.release()
                    result.update(server_ms=(time.perf_counter() - start) * 1000, server_reply_ns=time.time_ns())
                    loop.call_soon_threadsafe(self.reply, stream_id, result, not shared)
                threading.Thread(target=work, daemon=True).start()
                return

            def control():
                try:
                    if operation == "ping":
                        result = {}
                    else:
                        with slot, policy_lock:
                            if operation == "select_task":
                                result = policy.select_task(request["task"])
                            elif operation == "initialize":
                                result = policy.initialize(request)
                            elif operation == "describe":
                                result = policy.describe()
                            else:
                                raise ValueError("Unsupported operation")
                    message = dict(base, status="ok", **result)
                except (ValueError, KeyError, TypeError) as exc:
                    message = dict(base, status="error", error=str(exc))
                loop.call_soon_threadsafe(self.reply, stream_id, message, True)
            threading.Thread(target=control, daemon=True).start()

    return Protocol


async def serve_quic(host, port, policy):
    from wireless_rtc.isr.live_quic import self_signed
    config = QuicConfiguration(is_client=False, alpn_protocols=[ALPN], idle_timeout=60.0,
                               max_stream_data=4 * 1024 * 1024, max_data=64 * 1024 * 1024)
    config.certificate, config.private_key = self_signed("wireless-rtc-live")
    await serve(host, port, configuration=config,
                create_protocol=make_protocol(policy, threading.Lock(), threading.Lock()))
    print(f"QUIC policy server on {host}:{port}/udp", flush=True)
    await asyncio.Future()


if __name__ == "__main__":
    import argparse
    from wireless_rtc.server.policies import PolicyRegistry
    parser = argparse.ArgumentParser(description="QUIC policy server for live OR-QUIC / FIS rollouts")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=4434)
    parser.add_argument("--checkpoint-dir", required=True)
    args = parser.parse_args()
    asyncio.run(serve_quic(args.host, args.port, PolicyRegistry(args.checkpoint_dir)))
