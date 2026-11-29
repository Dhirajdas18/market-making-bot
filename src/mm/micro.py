"""What a quote faces: spreads, trade signs, and how the mid moves after a trade.

Conventions: prices in quote currency, times in ms (matching-engine time), spreads in basis points
of the mid. A trade's prevailing quote is the last one stamped strictly before the trade, so a
quote change the trade itself caused is never used.
"""

import numpy as np
import pandas as pd

HORIZONS_MS = (1_000, 10_000, 60_000)


def clean(q: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop crossed or locked quotes (bid >= ask); return the rest and how many were dropped."""
    bad = q["bid"].to_numpy() >= q["ask"].to_numpy()
    return q.loc[~bad].reset_index(drop=True), int(bad.sum())


def quoted(q: pd.DataFrame, tick: float | None = None) -> pd.DataFrame:
    """Mid and quoted spread for each quote."""
    mid = (q["bid"] + q["ask"]) / 2
    out = pd.DataFrame({"ts": q["ts"].to_numpy(), "mid": mid.to_numpy(),
                        "spread_bp": ((q["ask"] - q["bid"]) / mid * 1e4).to_numpy()})
    if tick:
        out["spread_ticks"] = np.rint((q["ask"] - q["bid"]).to_numpy() / tick)
    return out


def time_weighted(x: np.ndarray, ts: np.ndarray, end: int) -> float:
    """Mean of x with each value weighted by how long it lasted (the last one until `end`)."""
    ts = np.asarray(ts, dtype="int64")
    dur = np.diff(np.append(ts, end)).astype(float)
    return float(np.sum(np.asarray(x, dtype=float) * dur) / dur.sum())


def match(trades: pd.DataFrame, qt: pd.DataFrame) -> pd.DataFrame:
    """Each trade with the mid of the last quote stamped strictly before it."""
    m = pd.merge_asof(trades.sort_values("ts"), qt[["ts", "mid"]].sort_values("ts"), on="ts",
                      allow_exact_matches=False, direction="backward")
    return m.dropna(subset=["mid"]).reset_index(drop=True)


def taker_orders(trades: pd.DataFrame) -> pd.DataFrame:
    """Merge fills with the same ms and side into one aggressor order (qty, VWAP, worst)."""
    t = trades.assign(notional=trades["price"] * trades["qty"])
    g = t.groupby(["ts", "sign"], sort=True)
    o = g.agg(qty=("qty", "sum"), notional=("notional", "sum"), hi=("price", "max"),
              lo=("price", "min"), fills=("price", "size")).reset_index()
    o["price"] = o["notional"] / o["qty"]
    o["worst"] = np.where(o["sign"] > 0, o["hi"], o["lo"])
    return o[["ts", "sign", "qty", "price", "worst", "fills"]]


def mid_after(qt: pd.DataFrame, ts: np.ndarray, h_ms: int) -> np.ndarray:
    """The last mid stamped at or before ts + h."""
    qts = qt["ts"].to_numpy()
    i = np.searchsorted(qts, np.asarray(ts) + h_ms, side="right") - 1
    return qt["mid"].to_numpy()[np.clip(i, 0, None)]


def effective_bp(p, m, s):
    """What the taker paid over the mid, both ways: 2·s·(p − m)/m."""
    return 2 * s * (p - m) / m * 1e4


def realised_bp(p, m, m_h, s):
    """What the maker kept once the mid had moved on: 2·s·(p − m_h)/m."""
    return 2 * s * (p - m_h) / m * 1e4


def impact_bp(m, m_h, s):
    """How far the mid moved the taker's way (the maker's adverse selection): 2·s·(m_h − m)/m."""
    return 2 * s * (m_h - m) / m * 1e4


def roll_bp(prices: np.ndarray) -> float:
    """Roll (1984): spread = 2·√(−cov(Δp_t, Δp_t−1)), in bp of the mean price; NaN if cov >= 0."""
    dp = np.diff(np.asarray(prices, dtype=float))
    c = np.cov(dp[1:], dp[:-1])[0, 1]
    return float(2 * np.sqrt(-c) / np.mean(prices) * 1e4) if c < 0 else float("nan")
