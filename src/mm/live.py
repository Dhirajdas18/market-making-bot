"""The live paper bot: the backtest's bots on Binance's free stream. Paper only: no account, no
keys, no order ever leaves this machine.

Everything runs in exchange time (each message's `T`), exactly as the backtest: at each whole
second t the bots quote from the last book stamped at or before t, and settle against trades
stamped in (t + latency, t + 1 s + latency]. A step is processed only once the stream has moved
past its window, so a recorded session replays to the same result offline (`frames`). Run on
demand only (`mm paper --minutes N`); nothing runs in the background.
"""

import asyncio
import bisect
import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mm import binance, engine, symbols

PUBLIC = "wss://fstream.binance.com/public/stream?streams={s}@bookTicker"
MARKET = "wss://fstream.binance.com/market/stream?streams={s}@aggTrade/{s}@markPrice@1s"
STALE_MS = 5000
SLACK_MS = 1000  # wait this long past a window's end, on the slower stream, for late messages


class Session:
    def __init__(self, params: dict[str, dict], latency_ms: int = 250, loss_limit: float = 50.0):
        self.params = {k: dict(v) for k, v in params.items()}
        self.user_tick = {k: v.get("tick") for k, v in params.items()}
        self.lat, self.loss_limit = latency_ms, loss_limit
        self.books: list[tuple] = []
        self.book_t: list[int] = []
        self.trades: list[tuple] = []
        self.trade_t: list[int] = []
        self.funding: dict[int, float] = {}
        self.applied: set[int] = set()
        self.bots: dict[str, engine.Bot] = {}
        self.stopped: dict[str, dict | None] = dict.fromkeys(self.params)
        self.first_t = self.next_t = None
        self.steps_done = 0
        self.prev_mid = None
        self.last_book = None
        self.recv = {"book": None, "market": None}  # last local receive time per stream
        self.reconnects = 0
        self.market_t = None
        self.late = {"books": 0, "trades": 0}  # arrived after their window was settled

    def on_book(self, T, u, bid, bq, ask, aq, recv):
        self.books.append((T, u, bid, bq, ask, aq, recv))
        self.book_t.append(T)
        self.recv["book"] = recv
        if self.steps_done and T <= self.next_t - 1000:
            self.late["books"] += 1
        if self.first_t is None:
            self.first_t = self.next_t = (T // 1000 + 1) * 1000

    def on_trade(self, T, price, qty, sign, recv):
        self.trades.append((T, price, qty, sign, recv))
        self.trade_t.append(T)
        if self.steps_done and T <= self.next_t + self.lat:
            self.late["trades"] += 1
        self.on_market_time(T, recv)

    def on_funding(self, next_time: int, rate: float):
        self.funding[next_time] = rate  # the latest estimate before that time is what settles

    def on_market_time(self, T: int, recv: int | None = None) -> None:
        self.market_t = T  # the market stream's clock: trades, plus mark price every second
        if recv is not None:
            self.recv["market"] = recv

    def horizon(self) -> int | None:
        """Stream time every window up to which is complete: the slower stream, less SLACK_MS."""
        if not self.book_t or self.market_t is None:
            return None
        return min(self.book_t[-1], self.market_t) - SLACK_MS

    def stale(self, now_local: int) -> bool:
        # a stream not heard from yet holds back steps (horizon) rather than counting as stale
        return any(r is not None and now_local - r > STALE_MS for r in self.recv.values())

    def advance(self, now_stream: int) -> None:
        """Process every step whose window has closed by `now_stream`."""
        while self.next_t is not None and self.next_t + 1000 + self.lat <= now_stream:
            self._step(self.next_t)
            self.next_t += 1000

    def _step(self, t: int) -> None:
        i = bisect.bisect_right(self.book_t, t) - 1
        _, _, bid, bq, ask, aq, _ = self.books[i]
        mid = (bid + ask) / 2
        ret = 0.0 if self.prev_mid is None else math.log(mid / self.prev_mid)
        self.prev_mid, self.last_book = mid, (bid, ask)
        a = bisect.bisect_right(self.trade_t, t + self.lat)
        b = bisect.bisect_right(self.trade_t, t + 1000 + self.lat)
        lo, hi = math.inf, -math.inf
        for _, px, _, sg, _ in self.trades[a:b]:
            if sg < 0:
                lo = min(lo, px)
            else:
                hi = max(hi, px)
        if not self.bots:
            for name, p in self.params.items():
                self.bots[name] = engine.Bot(p, p["size_usdt"] / mid)
        if self.steps_done == min(p["warmup"] for p in self.params.values()):
            tick = symbols.infer_tick(np.array([x for bk in self.books for x in (bk[2], bk[4])]))
            for name, bot in self.bots.items():
                bot.p["tick"] = self.user_tick[name] or tick
        for ft, rate in self.funding.items():
            if ft <= t and ft not in self.applied:
                for bot in self.bots.values():
                    bot.add_funding(ft, rate)
                self.applied.add(ft)
        for name, bot in self.bots.items():
            if self.stopped[name] is not None:
                continue
            bot.p.setdefault("tick", math.nan)  # set from the stream when the warm-up ends
            bot.decide(t, bid, ask, bq, aq, ret)
            bot.settle(lo, hi)
            if bot.mark(mid) < -self.loss_limit:
                self.stopped[name] = {**bot.finish(bid, ask), "stopped_at": t, "reason": "loss"}
        self.steps_done += 1

    def finish(self, reason: str = "end") -> dict:
        out = {}
        for name, bot in self.bots.items():
            out[name] = self.stopped[name] or {**bot.finish(*self.last_book), "reason": reason}
        return out

    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        q = pd.DataFrame([b[:6] for b in self.books],
                         columns=["ts", "update_id", "bid", "bid_qty", "ask", "ask_qty"])
        tr = pd.DataFrame([x[:4] for x in self.trades], columns=["ts", "price", "qty", "sign"])
        return (q.sort_values(["ts", "update_id"], kind="stable").reset_index(drop=True),
                tr.sort_values("ts", kind="stable").reset_index(drop=True))

    def lags(self) -> dict:
        """Arrival delay (local receive − exchange time, ms), clock offset included."""
        bl = np.array([b[6] - b[0] for b in self.books], float)
        tl = np.array([x[4] - x[0] for x in self.trades], float)
        def pct(a):
            return {k: float(np.percentile(a, v)) for k, v in (("p50", 50), ("p95", 95))} \
                if len(a) else {}

        out_of_order = int(np.sum(np.diff(self.book_t) < 0)) if len(self.book_t) > 1 else 0
        return {"book": pct(bl), "trade": pct(tl), "book_out_of_order": out_of_order,
                "books": len(bl), "trades": len(tl), "reconnects": self.reconnects,
                "late_books": self.late["books"], "late_trades": self.late["trades"]}


def _ms() -> int:
    return int(time.time() * 1000)


async def run(symbol: str, minutes: float, params: dict[str, dict], loss_limit: float,
              latency_ms: int = 250) -> tuple[Session, dict]:
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosed

    s = Session(params, latency_ms, loss_limit)
    sym = symbol.lower()
    end = time.time() + minutes * 60
    reason = "end"

    async def feed(url, handle):
        # reconnect on drops (websockets' backoff); a gap over STALE_MS stops the session as stale
        async for ws in connect(url):
            try:
                async for msg in ws:
                    handle(json.loads(msg)["data"])
            except ConnectionClosed:
                s.reconnects += 1
                continue

    def on_book(d):
        s.on_book(d["T"], d["u"], float(d["b"]), float(d["B"]), float(d["a"]), float(d["A"]), _ms())

    def on_market(d):
        if d["e"] == "aggTrade":
            s.on_trade(d["T"], float(d["p"]), float(d["q"]), -1 if d["m"] else 1, _ms())
        elif d["e"] == "markPriceUpdate":
            s.on_market_time(int(d["E"]), _ms())
            s.on_funding(int(d["T"]), float(d["r"]))

    tasks = [asyncio.create_task(feed(PUBLIC.format(s=sym), on_book)),
             asyncio.create_task(feed(MARKET.format(s=sym), on_market))]
    last_print = time.time()
    try:
        while time.time() < end:
            await asyncio.sleep(0.2)
            failed = [t for t in tasks if t.done() and t.exception()]
            if failed:  # a fatal feed error ends the session; what was recorded is kept
                reason = f"feed error: {failed[0].exception()!r}"
                break
            if (h := s.horizon()) is not None:
                s.advance(h)
            if s.stale(_ms()):
                reason = "stale stream"
                break
            if time.time() - last_print >= 60 and s.bots:
                mid = s.prev_mid or 0.0
                print(f"{dt.datetime.now():%H:%M:%S} " + "; ".join(
                    f"{n}: P&L {b.mark(mid):+.2f} USDT, fills {b.fills}, q {b.q}"
                    for n, b in s.bots.items()), flush=True)
                last_print = time.time()
            if all(v is not None for v in s.stopped.values()):
                reason = "all stopped"
                break
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return s, s.finish(reason)


def save(s: Session, results: dict, symbol: str) -> Path:
    stamp = dt.datetime.fromtimestamp(s.first_t / 1000, dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    out = binance.data_dir().parent / "live" / f"{symbol}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    q, tr = s.frames()
    q.to_parquet(out / "quotes.parquet", index=False)
    tr.to_parquet(out / "trades.parquet", index=False)
    info = {"symbol": symbol, "first_t": s.first_t, "next_t": s.next_t, "steps": s.steps_done,
            "latency_ms": s.lat, "loss_limit": s.loss_limit, "params": s.params,
            "funding": {str(k): v for k, v in s.funding.items() if k in s.applied},
            "results": results, "lags": s.lags()}
    (out / "session.json").write_text(json.dumps(info, indent=1, default=float))
    return out
