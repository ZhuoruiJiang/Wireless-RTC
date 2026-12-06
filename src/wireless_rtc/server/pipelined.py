"""Policy server for live SEQ/OR rollouts over one TCP connection.

Requests may be pipelined (OR). The server has a single inference slot and no queue:
an `infer` request that arrives while another inference runs is answered at once
with status "busy" (same rule as the simulator, docs/isr_design.md). Replies are
written as soon as they are ready, so they may come back in a different order than
requests were sent; the client matches them by request_id.
"""
import socket
import socketserver
import threading
import time

from wireless_rtc.protocol.messages import receive_message, send_message


def make_pipelined_server(host, port, policy, service_hold_ms=0.0):
    policy_lock = threading.Lock()      # policy state and RNG
    slot = threading.Lock()             # the single inference slot

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            write_lock = threading.Lock()

            def reply(message):
                with write_lock:
                    try:
                        send_message(self.wfile, message)
                    except (OSError, ValueError):
                        pass

            def infer(request, received_ns):
                start = time.perf_counter()
                try:
                    with policy_lock:
                        result = policy.infer(request)
                    if service_hold_ms:
                        time.sleep(max(0.0, service_hold_ms / 1000 - (time.perf_counter() - start)))
                    response = dict(request_id=request["request_id"], status="ok", **result)
                except (ValueError, KeyError, TypeError) as exc:
                    response = dict(request_id=request.get("request_id"), status="error", error=str(exc))
                finally:
                    slot.release()
                response.update(server_recv_ns=received_ns, server_reply_ns=time.time_ns(),
                                server_ms=(time.perf_counter() - start) * 1000,
                                episode_key=request.get("episode_key"))
                reply(response)

            while True:
                try:
                    request = receive_message(self.rfile)
                except (EOFError, OSError, ValueError):
                    return
                received_ns = time.time_ns()
                operation = request.get("operation")
                if operation == "infer":
                    if slot.acquire(blocking=False):
                        threading.Thread(target=infer, args=(request, received_ns), daemon=True).start()
                    else:
                        reply(dict(request_id=request.get("request_id"), status="busy",
                                   episode_key=request.get("episode_key"),
                                   server_recv_ns=received_ns, server_reply_ns=time.time_ns()))
                    continue
                try:
                    if operation == "ping":
                        result = {}
                    elif operation in ("describe", "select_task", "initialize"):
                        with slot:            # never while an inference is running
                            with policy_lock:
                                result = getattr(policy, operation)(*([request["task"]] if operation == "select_task" else
                                                                      [] if operation == "describe" else [request]))
                    else:
                        raise ValueError("Unsupported operation")
                    response = dict(request_id=request.get("request_id"), status="ok", **result)
                except (ValueError, KeyError, TypeError) as exc:
                    response = dict(request_id=request.get("request_id"), status="error", error=str(exc))
                reply(response)

    class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    return Server((host, port), Handler)


def serve_pipelined(host, port, policy, service_hold_ms=0.0):
    with make_pipelined_server(host, port, policy, service_hold_ms) as server:
        print(f"Pipelined policy server on {host}:{server.server_address[1]}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    import argparse
    from wireless_rtc.server.policies import PolicyRegistry
    parser = argparse.ArgumentParser(description="Policy server for live SEQ/OR rollouts")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--checkpoint-dir", required=True)
    args = parser.parse_args()
    serve_pipelined(args.host, args.port, PolicyRegistry(args.checkpoint_dir))
