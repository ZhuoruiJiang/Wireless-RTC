import unittest

from wireless_rtc.isr.logic import (ClientBook, ServerBook, CensoredQuantile, SUPERSEDED,
                                    EXPIRED, UPLOAD_STUCK)


class ClientBookTest(unittest.TestCase):
    def test_adopting_newer_reply_cancels_older_live_requests_in_isr(self):
        book = ClientBook("isr")
        book.sent(1, tick=0, now_ms=0)
        book.upload_acknowledged(1)
        book.sent(2, tick=2, now_ms=40)
        book.upload_acknowledged(2)
        adopted, cancels = book.reply(2, now_ms=70)
        self.assertTrue(adopted)
        self.assertEqual([(c.request_id, c.code) for c in cancels], [(1, SUPERSEDED)])
        self.assertFalse(cancels[0].reset_upload)   # its upload had been acknowledged
        self.assertTrue(cancels[0].stop_reply)
        self.assertEqual(book.requests[1].state, "cancelled")

    def test_or_and_isr_a_never_cancel(self):
        for mode in ("or", "isr_a"):
            book = ClientBook(mode)
            book.sent(1, tick=0, now_ms=0)
            self.assertEqual(book.sent(2, tick=2, now_ms=100), [])
            self.assertEqual(book.reply(2, now_ms=120)[1], [])
            self.assertEqual(book.tick(50), [])

    def test_stuck_upload_is_reset_when_a_newer_request_is_sent(self):
        book = ClientBook("isr")
        book.sent(1, tick=0, now_ms=0)
        cancels = book.sent(2, tick=2, now_ms=40)
        self.assertEqual([(c.request_id, c.code, c.reset_upload) for c in cancels], [(1, UPLOAD_STUCK, True)])

    def test_transport_probe_timeout_extends_the_upload_deadline(self):
        book = ClientBook("isr")
        book.sent(1, tick=0, now_ms=0)
        # 30 ms RTT path: PTO ~ 63 ms, so an unacknowledged upload 40 ms old is not stuck yet
        self.assertEqual(book.sent(2, tick=2, now_ms=40, upload_deadline_ms=63), [])
        cancels = book.sent(3, tick=4, now_ms=80, upload_deadline_ms=63)
        self.assertEqual([(c.request_id, c.code) for c in cancels], [(1, UPLOAD_STUCK)])

    def test_recent_unacked_upload_is_kept(self):
        book = ClientBook("isr")
        book.sent(1, tick=0, now_ms=0)
        self.assertEqual(book.sent(2, tick=1, now_ms=20), [])

    def test_expired_requests_are_cancelled(self):
        book = ClientBook("isr", horizon=8)
        book.sent(1, tick=0, now_ms=0)
        book.upload_acknowledged(1)
        self.assertEqual(book.tick(7), [])
        self.assertEqual([(c.request_id, c.code) for c in book.tick(8)], [(1, EXPIRED)])

    def test_late_older_reply_is_not_adopted(self):
        book = ClientBook("isr_a")
        book.sent(1, tick=0, now_ms=0)
        book.sent(2, tick=2, now_ms=40)
        self.assertTrue(book.reply(2, now_ms=60)[0])
        self.assertFalse(book.reply(1, now_ms=90)[0])
        self.assertEqual(book.adopted_tick, 2)

    def test_busy_reply_is_not_adopted(self):
        book = ClientBook("isr")
        book.sent(1, tick=0, now_ms=0)
        self.assertEqual(book.reply(1, now_ms=10, busy=True), (False, []))
        self.assertEqual(book.requests[1].state, "busy")


class ServerBookTest(unittest.TestCase):
    def test_busy_and_stale(self):
        server = ServerBook("isr")
        self.assertEqual(server.arrived(4), "accept")
        self.assertEqual(server.arrived(6), "busy")
        server.finished(1, 4)
        self.assertEqual(server.arrived(2), "stale")    # older than tick 4, already inferred
        self.assertEqual(server.arrived(6), "accept")

    def test_or_server_does_not_skip_stale(self):
        server = ServerBook("or")
        server.arrived(4)
        server.finished(1, 4)
        self.assertEqual(server.arrived(2), "accept")

    def test_new_reply_supersedes_older_replies_in_transit(self):
        server = ServerBook("isr")
        server.arrived(2)
        self.assertEqual(server.finished(10, 2), [])
        server.arrived(4)
        self.assertEqual(server.finished(11, 4), [10])
        server.reply_delivered(11)
        self.assertEqual(server.sending, {})


class CensoredQuantileTest(unittest.TestCase):
    def test_outstanding_requests_raise_the_estimate(self):
        book = ClientBook("isr")
        for i in range(4):
            book.sent(i, tick=2 * i, now_ms=40 * i)
            book.reply(i, now_ms=40 * i + 30)
        for i in range(4, 8):
            book.sent(i, tick=2 * i, now_ms=40 * i)   # outage: no replies
        q = CensoredQuantile(window=8, q=0.5)
        q.update(book.requests, now_ms=400)
        self.assertGreater(q.estimate(), 30)          # censored values (>= 120 ms) above the median

    def test_busy_replies_excluded(self):
        book = ClientBook("or")
        book.sent(1, tick=0, now_ms=0)
        book.reply(1, now_ms=2, busy=True)
        book.sent(2, tick=2, now_ms=40)
        book.reply(2, now_ms=90)
        q = CensoredQuantile(window=8, q=0.5)
        q.update(book.requests, now_ms=100)
        self.assertEqual(q.estimate(), 50)


if __name__ == "__main__":
    unittest.main()
