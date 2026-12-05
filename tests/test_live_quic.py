import asyncio
import random
import shutil
import socket
import tempfile
import unittest
from pathlib import Path

try:
    import aioquic  # noqa: F401
    HAVE_AIOQUIC = True
except ImportError:
    HAVE_AIOQUIC = False


def free_udp_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _Upstream(asyncio.DatagramProtocol):
    def __init__(self, relay, client):
        self.relay, self.client = relay, client

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        if not self.relay.dropped():
            self.relay.transport.sendto(data, self.client)


class LossyRelay(asyncio.DatagramProtocol):
    """Per-client UDP relay with periodic blackouts (like a NAT on a bad link)."""

    def __init__(self, upstream, blackout_s=0.3, every_s=1.0, loss=0.0, seed=1):
        self.upstream, self.mappings = upstream, {}
        self.blackout_s, self.every_s, self.loss = blackout_s, every_s, loss
        self.rng = random.Random(seed)

    def dropped(self):
        t = asyncio.get_running_loop().time() % self.every_s
        return t < self.blackout_s or self.rng.random() < self.loss

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        loop = asyncio.get_running_loop()
        if addr not in self.mappings:
            self.mappings[addr] = None

            async def open_mapping():
                _, proto = await loop.create_datagram_endpoint(lambda: _Upstream(self, addr),
                                                               remote_addr=self.upstream)
                self.mappings[addr] = proto
            loop.create_task(open_mapping())
        proto = self.mappings[addr]
        if proto is not None and not self.dropped():
            proto.transport.sendto(data)


@unittest.skipUnless(HAVE_AIOQUIC, "aioquic not installed (pip install -e .[isr])")
class LiveQuicLoopbackTest(unittest.TestCase):
    def run_probe(self, duration_s, relay=None):
        from wireless_rtc.isr.live_quic import run_precise, run_probe, serve_probe
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        server_port = free_udp_port()

        async def main():
            server = asyncio.ensure_future(serve_probe("127.0.0.1", server_port, root / "server", 10.0))
            await asyncio.sleep(0.3)
            port = server_port
            if relay is not None:
                port = free_udp_port()
                await asyncio.get_running_loop().create_datagram_endpoint(
                    lambda: relay(("127.0.0.1", server_port)), local_addr=("127.0.0.1", port))
            try:
                return await run_probe("127.0.0.1", port, root / "client", duration_s,
                                       modes=("or", "isr_a", "isr"), qlog=False)
            finally:
                server.cancel()

        return run_precise(main())[1]

    def test_clean_link_answers_every_request_every_40_ms(self):
        books = self.run_probe(2.0)
        for mode, book in books.items():
            reqs = sorted(book.requests.values(), key=lambda r: r.tick)
            self.assertGreaterEqual(len(reqs), 48, mode)
            self.assertTrue(all(r.state == "answered" for r in reqs), mode)
            self.assertEqual({b.tick - a.tick for a, b in zip(reqs, reqs[1:])}, {2}, mode)
            latency = sorted(r.reply_ms - r.sent_ms for r in reqs)
            self.assertGreaterEqual(latency[len(latency) // 2], 9.0, mode)   # 10 ms server hold

    def test_isr_cancels_and_or_blocks_under_blackouts(self):
        books = self.run_probe(6.0, relay=lambda up: LossyRelay(up, blackout_s=0.3, every_s=1.0))
        isr, orr = books["isr"], books["or"]
        self.assertTrue(any(r.state in ("cancelled", "server_cancelled") for r in isr.requests.values()))
        self.assertFalse(any(r.state == "cancelled" for r in orr.requests.values()))
        worst = lambda book: max(r.reply_ms - r.sent_ms for r in book.requests.values() if r.adopted)
        self.assertLess(worst(isr), worst(orr))     # head-of-line blocking only on the shared stream


if __name__ == "__main__":
    unittest.main()
