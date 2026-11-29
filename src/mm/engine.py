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


class Bot:
    """One market maker stepped second by second: `decide` at t from the book at t, then `settle`
    with the deepest opposite trades of the window the quotes worked. The backtest and the live
    paper bot both drive this class, so they run the same steps."""

    def __init__(self, p: dict, units: float, funding: list[tuple[int, float]] = ()):
        self.p, self.units = p, units
        self.lam = 0.5 ** (1 / HALF_LIFE_S)
        self.var, self.r2, self.i = 0.0, [], -1
        self.fund, self.fi, self.t_prev = sorted(funding), 0, None
        self.q, self.cash = 0, 0.0
        self.fees = self.fund_paid = self.spread = 0.0
        self.fills = 0
        self.mid_sum = 0.0
        self.quote = (math.nan, math.nan, math.nan)  # bid, ask, mid at decision
        self.paths = {"q_path": [], "cash_path": [], "bid_path": [], "fill_prices": []}

    def add_funding(self, t: int, rate: float) -> None:
        self.fund.append((t, rate))
        self.fund.sort()

    def decide(self, t: int, bid_t: float, ask_t: float, bq: float, aq: float,
               ret: float) -> tuple[float, float]:
        p, warm = self.p, self.p["warmup"]
        self.i += 1
        i = self.i
        mid = (bid_t + ask_t) / 2
        self.mid_sum += mid
        self.r2.append(ret * ret)
        if i == warm:
            self.var = float(np.mean(self.r2[1:warm + 1])) if warm > 0 else 0.0
        elif i > warm:
            self.var = self.lam * self.var + (1 - self.lam) * self.r2[i]
        while self.fi < len(self.fund) and self.fund[self.fi][0] <= t:
            if self.t_prev is not None and self.fund[self.fi][0] > self.t_prev:
                pay = self.q * self.units * mid * self.fund[self.fi][1]
                self.cash -= pay
                self.fund_paid += pay
            self.fi += 1
        self.t_prev = t
        bid = ask = math.nan
        rv = math.sqrt(sum(self.r2[-RV_WINDOW:])) * 1e4
        if i >= warm and not (p["pull"] and rv > p["pull_level"]):
            fair = (bid_t * aq + ask_t * bq) / (aq + bq) if p["fair"] == "micro" else mid
            sig = math.sqrt(self.var) * 1e4
            db, da = quoting.glft_approx(self.q, p["gamma"], sig, p["A"], p["k"])
            tick = p["tick"]
            if self.q < p["Q"]:
                bid = min(math.floor(fair * (1 - db / 1e4) / tick + 1e-9) * tick, ask_t - tick)
            if self.q > -p["Q"]:
                ask = max(math.ceil(fair * (1 + da / 1e4) / tick - 1e-9) * tick, bid_t + tick)
        self.quote = (bid, ask, mid)
        return bid, ask

    def settle(self, lo: float, hi: float, record: bool = False) -> None:
        p, units = self.p, self.units
        bid, ask, mid = self.quote
        grid, opt, tick = p.get("grid", True), p["optimistic"], p["tick"]
        if bid == bid and crosses(lo, bid, tick, "bid", opt, grid):
            self.q += 1
            self.cash -= bid * units * (1 + p["maker"])
            self.fees += bid * units * p["maker"]
            self.spread += (mid - bid) * units
            self.fills += 1
            self.paths["fill_prices"].append(bid)
        if ask == ask and crosses(hi, ask, tick, "ask", opt, grid):
            self.q -= 1
            self.cash += ask * units * (1 - p["maker"])
            self.fees += ask * units * p["maker"]
            self.spread += (ask - mid) * units
            self.fills += 1
            self.paths["fill_prices"].append(ask)
        if record:
            self.paths["q_path"].append(self.q)
            self.paths["cash_path"].append(self.cash)
            self.paths["bid_path"].append(bid)

    def mark(self, mid: float) -> float:
        """P&L if the inventory were valued at the mid (no exit cost)."""
        return self.cash + self.q * self.units * mid

    def finish(self, bid_last: float, ask_last: float, record: bool = False) -> dict:
        """Flatten at the touch, paying the taker fee, and return the day's results."""
        p, units, q = self.p, self.units, self.q
        cash, fees = self.cash, self.fees
        if q > 0:
            cash += q * units * bid_last * (1 - p["taker"])
            fees += q * units * bid_last * p["taker"]
        elif q < 0:
            cash -= -q * units * ask_last * (1 + p["taker"])
            fees += -q * units * ask_last * p["taker"]
        n = self.i + 1
        notional = self.fills * units * (self.mid_sum / n if n else 0.0)
        out = {"pnl": cash, "fees": fees, "funding": self.fund_paid, "spread": self.spread,
               "inventory": cash - self.spread + fees + self.fund_paid, "fills": self.fills,
               "notional": notional, "end_q": q}
        if record:
            out.update(self.paths)
        return out


def run_day(steps: pd.DataFrame, p: dict, funding: list[tuple[int, float]],
            record: bool = False) -> dict:
    t = steps["t"].to_numpy()
    bid_t, ask_t = steps["bid"].to_numpy(float), steps["ask"].to_numpy(float)
    bq, aq = steps["bid_qty"].to_numpy(float), steps["ask_qty"].to_numpy(float)
    ret, lo, hi = (steps[c].to_numpy(float) for c in ("ret", "lo_sell", "hi_buy"))
    bot = Bot(p, p["size_usdt"] / ((bid_t[0] + ask_t[0]) / 2), funding)
    for i in range(len(t)):
        bot.decide(int(t[i]), bid_t[i], ask_t[i], bq[i], aq[i], ret[i])
        bot.settle(lo[i], hi[i], record)
    return bot.finish(bid_t[-1], ask_t[-1], record)
