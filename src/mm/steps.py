"""A day of ticks reduced to one row per second, the backtest's decision clock.

At each whole second t the strategy sees the book stamped at or before t. Its quotes work from
t + latency to t + 1 s + latency, so a step's fills come only from trades in that window: the
lowest sell-aggressor price (lo_sell) and the highest buy-aggressor price (hi_buy).
"""

import numpy as np
import pandas as pd


def reduce_day(q: pd.DataFrame, trades: pd.DataFrame, latency_ms: int, start: int,
               end: int) -> pd.DataFrame:
    n = (end - start - 1000 - latency_ms) // 1000 + 1  # last window ends by `end`
    t = start + np.arange(n, dtype=np.int64) * 1000
    qts = q["ts"].to_numpy()
    i = np.searchsorted(qts, t, "right") - 1
    if np.any(i < 0):
        first = np.argmax(i >= 0)
        t, i = t[first:], i[first:]
    out = pd.DataFrame({"t": t, **{c: q[c].to_numpy()[i]
                                   for c in ("bid", "bid_qty", "ask", "ask_qty")}})
    mid = (out["bid"] + out["ask"]).to_numpy() / 2
    out["ret"] = np.concatenate([[0.0], np.diff(np.log(mid))])
    lo, hi = np.full(len(t), np.inf), np.full(len(t), -np.inf)
    if len(trades):
        ts = trades["ts"].to_numpy()
        k = np.floor_divide(ts - t[0] - latency_ms - 1, 1000)
        ok = (k >= 0) & (k < len(t))
        px, sg = trades["price"].to_numpy(float), trades["sign"].to_numpy()
        np.minimum.at(lo, k[ok & (sg < 0)], px[ok & (sg < 0)])
        np.maximum.at(hi, k[ok & (sg > 0)], px[ok & (sg > 0)])
    out["lo_sell"], out["hi_buy"] = lo, hi
    return out
