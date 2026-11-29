import numpy as np
import pytest

from mm import engine, live, steps

P = {"gamma": 1.0, "fair": "micro", "pull": True, "pull_level": 9.0, "A": 0.07, "k": 0.74,
     "Q": 10, "size_usdt": 100.0, "maker": 0.0002, "taker": 0.0005, "optimistic": False,
     "warmup": 20}


def _feed(seed=0, seconds=200):
    rng = np.random.default_rng(seed)
    t0 = 1_700_000_000_000
    books, trades, mid = [], [], 300.0  # 1 bp < 1 tick, so quotes sit near the touch
    for k in range(seconds * 10):  # a book every 100 ms, a trade most of them
        t = t0 + k * 100 + int(rng.integers(0, 50))
        mid += 0.1 * rng.choice([-1, 0, 0, 1])
        bid = round(mid - 0.05, 1)
        books.append((t, k, bid, float(rng.integers(1, 9)), round(bid + 0.1, 1),
                      float(rng.integers(1, 9))))
        if rng.random() < 0.7:
            side = rng.choice([-1, 1])
            step = rng.integers(0, 9) if side < 0 else -rng.integers(1, 10)
            px = round(bid - 0.1 * step, 1)
            trades.append((t + int(rng.integers(1, 40)), px, 0.01, int(side)))
    return books, sorted(trades)


def test_live_session_equals_offline_replay():
    books, trades = _feed()
    s = live.Session({"a": dict(P), "b": dict(P, gamma=0.01, pull=False)}, latency_ms=250)
    for b in books:
        s.on_book(*b, recv=b[0] + 30)
    for t in trades:
        s.on_trade(*t, recv=t[0] + 30)
    s.advance(books[-1][0])
    res = s.finish()
    q, tr = s.frames()
    st = steps.reduce_day(q, tr, 250, start=s.first_t, end=s.next_t + 250)
    assert len(st) == s.steps_done
    for name, p in s.params.items():
        off = engine.run_day(st, dict(p, tick=0.1), funding=[])
        assert res[name]["pnl"] == pytest.approx(off["pnl"]) and res[name]["fills"] == off["fills"]
    assert res["a"]["fills"] + res["b"]["fills"] > 0


def test_kill_switch_stops_a_losing_bot_and_stale_stream_stops_all():
    books, trades = _feed(1)
    # a limit below zero trips at once: checks the switch, not the strategy
    s = live.Session({"a": dict(P, gamma=0.001, pull=False)}, latency_ms=250, loss_limit=-1.0)
    for b in books:
        s.on_book(*b, recv=b[0])
    for t in trades:
        s.on_trade(*t, recv=t[0])
    s.advance(books[-1][0])
    assert s.stopped["a"]["reason"] == "loss" and s.finish()["a"]["reason"] == "loss"
    s2 = live.Session({"a": dict(P)}, latency_ms=250)
    s2.on_book(*books[0], recv=books[0][0])
    assert s2.stale(now_local=books[0][0] + 6000) and not s2.stale(now_local=books[0][0] + 1000)


def test_run_reconnects_after_a_dropped_stream_and_keeps_the_session(monkeypatch):
    """The 2026-11-29 BTC session died on a dropped socket and lost an hour: now a drop
    reconnects, and the session still ends normally with everything recorded."""
    import asyncio
    import json

    import websockets.asyncio.client as wc
    from websockets.exceptions import ConnectionClosedError

    t0 = live._ms()

    class WS:
        def __init__(self, msgs, drop):
            self.msgs, self.drop = msgs, drop

        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            for m in self.msgs:
                await asyncio.sleep(0.001)
                yield json.dumps({"data": m})
            if self.drop:
                raise ConnectionClosedError(None, None)
            await asyncio.sleep(60)

    def fake_connect(url):
        async def gen():
            if "bookTicker" in url:
                book = [{"T": t0 + i * 100, "u": i, "b": "300.0", "B": "1", "a": "300.1",
                         "A": "1"} for i in range(40)]
                yield WS(book[:20], drop=True)
                yield WS(book[20:], drop=False)
            else:
                mark = [{"e": "markPriceUpdate", "E": t0 + i * 1000, "T": t0 + 10**7, "r": "0.0001"}
                        for i in range(5)]
                yield WS([{"e": "aggTrade", "T": t0 + 5, "p": "300.0", "q": "0.01", "m": True}]
                         + mark, drop=False)
        return gen()

    monkeypatch.setattr(wc, "connect", fake_connect)
    s, res = asyncio.run(live.run("TEST", 0.05, {"a": dict(P, warmup=1)}, 50.0))
    assert s.reconnects == 1 and len(s.books) == 40 and s.steps_done >= 1
    assert res["a"]["reason"] == "end"


def test_a_lagging_trade_stream_does_not_change_the_result():
    """In the BTC session the replay differed (547 fills against 549 live): stepping on the newest
    message of either stream misses trades that arrive over 1 s behind the book stream. A step now
    waits until both streams have passed its window."""
    books, trades = _feed(2)
    msgs = [(b[0] + 20, "b", b) for b in books] + [(t[0] + 1500, "t", t) for t in trades]
    s = live.Session({"a": dict(P, gamma=0.01, pull=False)}, latency_ms=250)
    for recv, kind, m in sorted(msgs, key=lambda x: x[0]):
        (s.on_book if kind == "b" else s.on_trade)(*m, recv=recv)
        h = s.horizon()
        if h is not None:
            s.advance(h)
    res = s.finish()
    q, tr = s.frames()
    st = steps.reduce_day(q, tr, 250, start=s.first_t, end=s.next_t + 250)
    off = engine.run_day(st, dict(s.params["a"], tick=0.1), funding=[])
    assert res["a"]["pnl"] == pytest.approx(off["pnl"]) and res["a"]["fills"] == off["fills"]


def test_a_silent_market_stream_is_stale_and_late_trades_are_counted():
    """Review: staleness watched the book stream only, and a trade arriving after its window was
    settled was dropped live without a trace (the replay still uses it)."""
    books, trades = _feed(3)
    s = live.Session({"a": dict(P)}, latency_ms=250)
    s.on_book(*books[0], recv=books[0][0])
    s.on_trade(*trades[0], recv=trades[0][0])
    s.on_book(*books[1], recv=books[0][0] + 6000)  # book keeps flowing, market goes quiet
    assert s.stale(now_local=books[0][0] + 6000)
    s2 = live.Session({"a": dict(P)}, latency_ms=250)
    for b in books:
        s2.on_book(*b, recv=b[0])
    for t in trades[:-50]:
        s2.on_trade(*t, recv=t[0])
    s2.advance(books[-1][0])
    for t in trades[-50:]:  # these windows are already settled
        s2.on_trade(*t, recv=t[0] + 10_000)
    assert s2.lags()["late_trades"] > 0


def test_funding_inside_a_session_matches_the_replay():
    books, trades = _feed(4)
    ft = (books[len(books) // 2][0] // 1000) * 1000
    s = live.Session({"a": dict(P, gamma=0.01, pull=False)}, latency_ms=250)
    s.on_funding(ft, 0.001)
    for b in books:
        s.on_book(*b, recv=b[0])
    for t in trades:
        s.on_trade(*t, recv=t[0])
    s.advance(books[-1][0])
    res = s.finish()
    assert s.applied == {ft}
    q, tr = s.frames()
    st = steps.reduce_day(q, tr, 250, start=s.first_t, end=s.next_t + 250)
    off = engine.run_day(st, dict(s.params["a"], tick=0.1), funding=[(ft, 0.001)])
    assert res["a"]["pnl"] == pytest.approx(off["pnl"]) and res["a"]["fills"] == off["fills"]
