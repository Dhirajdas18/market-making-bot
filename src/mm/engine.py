"""The market-making backtest: GLFT quotes on the one-second clock of real ticks.

Each step t: update the volatility estimate with the return into t; unless warming up or pulled,
quote GLFT's closed-form bid and ask around a fair value (the mid or the microprice), rounded away
from the mid to the tick and never crossing the book (post-only). The quotes work until the next
step: they fill when an opposite trade in (t + latency, t + 1 s + latency] goes through them
(pessimistic) or reaches them (optimistic). Funding is charged at its timestamps; at the end of the
day any inventory is sold at the bid or bought at the ask, paying the taker fee.
"""

import math

import numpy as np
import pandas as pd

from mm import quoting

HALF_LIFE_S = 300
RV_WINDOW = 60


def crosses(trade_px: float, quote: float, tick: float, side: str, optimistic: bool,
            grid: bool = True) -> bool:
    """Does the deepest opposite trade fill our quote? Compared in whole ticks (grid=True): a
    price computed as k·tick can differ from the parsed trade price in the last float bit.
    grid=False reproduces the float comparison the pre-registered check ran with."""
    if not math.isfinite(trade_px):
        return False
    if grid:
        trade_px, quote = round(trade_px / tick), round(quote / tick)
    if side == "bid":  # a sell at or below our bid
        return trade_px <= quote if optimistic else trade_px < quote
    return trade_px >= quote if optimistic else trade_px > quote


def run_day(steps: pd.DataFrame, p: dict, funding: list[tuple[int, float]],
            record: bool = False) -> dict:
    t = steps["t"].to_numpy()
    bid_t, ask_t = steps["bid"].to_numpy(float), steps["ask"].to_numpy(float)
    bq, aq = steps["bid_qty"].to_numpy(float), steps["ask_qty"].to_numpy(float)
    ret, lo, hi = (steps[c].to_numpy(float) for c in ("ret", "lo_sell", "hi_buy"))
    mid = (bid_t + ask_t) / 2
    micro = (bid_t * aq + ask_t * bq) / (aq + bq)
    fair_px = micro if p["fair"] == "micro" else mid
    units = p["size_usdt"] / mid[0]
    tick, Q, warm = p["tick"], p["Q"], p["warmup"]
    lam = 0.5 ** (1 / HALF_LIFE_S)
    var = float(np.mean(ret[1:warm + 1] ** 2)) if warm > 0 else 0.0
    r2 = ret**2
    rv = np.sqrt(np.convolve(r2, np.ones(RV_WINDOW))[: len(r2)]) * 1e4  # last 60 s, in bp
    fund = sorted(funding)
    fi = 0
    q, cash = 0, 0.0
    fees = fund_paid = spread = 0.0
    fills = 0
    paths = {"q_path": [], "cash_path": [], "bid_path": [], "fill_prices": []}
    for i in range(len(t)):
        if i > warm:
            var = lam * var + (1 - lam) * r2[i]
        while fi < len(fund) and fund[fi][0] <= t[i]:
            if i > 0 and fund[fi][0] > t[i - 1]:
                pay = q * units * mid[i] * fund[fi][1]
                cash -= pay
                fund_paid += pay
            fi += 1
        bid = ask = math.nan
        if i >= warm and not (p["pull"] and rv[i] > p["pull_level"]):
            sig = math.sqrt(var) * 1e4
            db, da = quoting.glft_approx(q, p["gamma"], sig, p["A"], p["k"])
            if q < Q:
                bid = min(math.floor(fair_px[i] * (1 - db / 1e4) / tick + 1e-9) * tick,
                          ask_t[i] - tick)
            if q > -Q:
                ask = max(math.ceil(fair_px[i] * (1 + da / 1e4) / tick - 1e-9) * tick,
                          bid_t[i] + tick)
        grid = p.get("grid", True)
        if bid == bid and crosses(lo[i], bid, tick, "bid", p["optimistic"], grid):
            q += 1
            cash -= bid * units * (1 + p["maker"])
            fees += bid * units * p["maker"]
            spread += (mid[i] - bid) * units
            fills += 1
            paths["fill_prices"].append(bid)
        if ask == ask and crosses(hi[i], ask, tick, "ask", p["optimistic"], grid):
            q -= 1
            cash += ask * units * (1 - p["maker"])
            fees += ask * units * p["maker"]
            spread += (ask - mid[i]) * units
            fills += 1
            paths["fill_prices"].append(ask)
        if record:
            paths["q_path"].append(q)
            paths["cash_path"].append(cash)
            paths["bid_path"].append(bid)
    notional = fills * units * float(np.mean(mid))
    if q > 0:
        cash += q * units * bid_t[-1] * (1 - p["taker"])
        fees += q * units * bid_t[-1] * p["taker"]
    elif q < 0:
        cash -= -q * units * ask_t[-1] * (1 + p["taker"])
        fees += -q * units * ask_t[-1] * p["taker"]
    out = {"pnl": cash, "fees": fees, "funding": fund_paid, "spread": spread,
           "inventory": cash - spread + fees + fund_paid, "fills": fills, "notional": notional,
           "end_q": q}
    if record:
        out.update(paths)
    return out
