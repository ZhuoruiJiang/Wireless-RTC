import socketserver
import threading
import time
from wireless_rtc.protocol.messages import incompressible_text, receive_message, send_message


MAX_PROBE_RESPONSE_BYTES = 4 * 1024 * 1024 - 4096


def make_server(host="127.0.0.1", port=8765, policy=None, response_delay=None):
    # Connections are served on separate threads so that independent probe
    # connections do not wait for each other. Every policy operation still runs
    # under one lock, so policy state and RNG are mutated serially as before.
    policy_lock = threading.Lock()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(300)
            while True:
                try:
                    request = receive_message(self.rfile)
                except (EOFError, OSError, ValueError):
                    return
                start = time.perf_counter()
                received_wall_ns = time.time_ns()
                try:
                    operation = request.get("operation")
                    if operation == "probe":
                        hold = float(request.get("hold_ms", 0))
                        if not 0 <= hold <= 10000:
                            raise ValueError("hold_ms must be in [0,10000]")
                        if hold:
                            time.sleep(hold / 1000)
                        size = request.get("response_bytes")
                        if size is None:
                            result = {"payload": request.get("payload", "")}
                        elif type(size) is not int or not 0 <= size <= MAX_PROBE_RESPONSE_BYTES:
                            raise ValueError("response_bytes must be an integer within the message limit")
                        else:  # Asymmetric probe: small/large response independent of request size.
                            result = {"payload": incompressible_text(size)}
                    elif operation in ("infer", "describe", "select_task", "initialize") and policy is not None:
                        with policy_lock:
                            result = handle_policy(operation, request)
                    else:
                        raise ValueError("Unsupported operation or no policy loaded")
                    response = dict(request_id=request["request_id"], status="ok",
                                    server_ms=(time.perf_counter()-start)*1000, **result)
                    if operation == "probe":  # server clock, for uplink/downlink and load analysis
                        response.update(server_recv_wall_ns=received_wall_ns, server_reply_wall_ns=time.time_ns())
                except (ValueError, KeyError, TypeError) as exc:
                    response = dict(request_id=request.get("request_id"), status="error", error=str(exc))
                try:
                    send_message(self.wfile, response)
                except OSError:
                    return

    def handle_policy(operation, request):
        if operation == "infer":
            result = policy.infer(request)
            injected_ms = response_delay.sample() if response_delay is not None else 0.
            wait_started = time.perf_counter()
            if injected_ms:
                time.sleep(injected_ms/1000)
            result.update(injected_delay_ms=injected_ms,
                          delay_sleep_ms=(time.perf_counter()-wait_started)*1000 if injected_ms else 0.)
        elif operation == "describe":
            result = policy.describe()
            result["response_delay"] = response_delay.describe() if response_delay is not None else {"kind":"none"}
        elif operation == "select_task":
            task = request["task"]
            if hasattr(policy,"select_task"):
                result = policy.select_task(task)
            else:
                result = policy.describe()
                if result.get("task") != task:
                    raise ValueError("Single-policy server cannot select this task; start with --checkpoint-dir")
            result["response_delay"] = response_delay.describe() if response_delay is not None else {"kind":"none"}
        else:  # initialize
            result = policy.initialize(request)
            if response_delay is not None:
                response_delay.reset(request["seed"])
        return result

    class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True
    return Server((host, port), Handler)


def serve(host, port, policy=None, response_delay=None):
    with make_server(host, port, policy, response_delay) as server:
        print(f"Listening on {host}:{server.server_address[1]}", flush=True)
        if response_delay is not None:
            print(f"Injected response delay: {response_delay.describe()}",flush=True)
        server.serve_forever()
