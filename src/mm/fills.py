"""Would a resting quote have filled, and what did the fill cost?

Binance publishes no per-order (L3) data, so a hypothetical order's fill is never observed. Four
rules bound it, for a small order that joins the back of the best level at t0 and keeps its price:

- through: an opposite trade strictly through our price (sure fill; lower bound);
- fifo: the queue ahead (the level's qty at t0) is traded first; cancels come only from behind us;
- capped: as fifo, but the queue ahead can never exceed what the book shows at our price;
- touch: any opposite trade at our price (upper bound).

Only trades stamped after t0 count. Prices compare on a 1e-8 integer grid.
"""

import numpy as np
import pandas as pd

RULES = ("through", "fifo", "capped", "touch")


def _grid(x) -> np.ndarray:
    return np.rint(np.asarray(x, dtype=float) * 1e8).astype(np.int64)


def place_times(q: pd.DataFrame, every_ms: int = 10_000, tail_ms: int = 120_000) -> np.ndarray:
    """One placement every `every_ms`, leaving `tail_ms` at the end for fills and markouts."""
    ts = q["ts"].to_numpy()
    return np.arange(ts[0] + every_ms, ts[-1] - tail_ms, every_ms, dtype=np.int64)


def orders_at_touch(q: pd.DataFrame, t: np.ndarray, side: str, size: float) -> pd.DataFrame:
    """Orders joining the back of the best bid (side 'bid') or ask at times t."""
    i = np.searchsorted(q["ts"].to_numpy(), t, side="right") - 1
    if np.any(i < 0):
        raise ValueError("placement before the first quote")
    px, qty = (q["bid"], q["bid_qty"]) if side == "bid" else (q["ask"], q["ask_qty"])
    return pd.DataFrame({"t0": t, "price": px.to_numpy()[i], "ahead0": qty.to_numpy()[i],
                         "size": size})


def _first(ok: np.ndarray, at_ts: np.ndarray, through: float) -> float:
    """Earliest of the first trade at our price where `ok` holds and the trade-through time."""
    hit = at_ts[np.argmax(ok)] if ok.any() else np.nan
    return float(np.fmin(hit, through))


def simulate_fills(orders: pd.DataFrame, q: pd.DataFrame, trades: pd.DataFrame, side: str,
                   size: float, horizon_ms: int = 60_000) -> pd.DataFrame:
    """Fill time under each rule (NaN = no fill within the horizon)."""
    buy = side == "bid"
    opp = -1 if buy else 1  # sellers hit our bid; buyers lift our ask
    t = trades[trades["sign"].to_numpy() == opp]
    tts, tpx, tqty = t["ts"].to_numpy(), _grid(t["price"]), t["qty"].to_numpy(dtype=float)
    qts = q["ts"].to_numpy()
    qpx = _grid(q["bid"] if buy else q["ask"])
    qqty = (q["bid_qty"] if buy else q["ask_qty"]).to_numpy(dtype=float)
    out = {f"t_{r}": np.full(len(orders), np.nan) for r in RULES}
    for n, (t0, price, ahead0) in enumerate(orders[["t0", "price", "ahead0"]].to_numpy()):
        p = int(round(price * 1e8))
        a, b = np.searchsorted(tts, t0, "right"), np.searchsorted(tts, t0 + horizon_ms, "right")
        wts, wpx, wq = tts[a:b], tpx[a:b], tqty[a:b]
        thr = wpx < p if buy else wpx > p
        if thr.any():
            out["t_through"][n] = wts[np.argmax(thr)]
        at = wpx == p
        if not at.any():
            for r in ("fifo", "capped", "touch"):
                out[f"t_{r}"][n] = out["t_through"][n]
            continue
        at_ts, cum = wts[at], np.cumsum(wq[at])

        through = out["t_through"][n]
        out["t_touch"][n] = _first(cum >= size, at_ts, through)
        out["t_fifo"][n] = _first(cum >= ahead0 + size, at_ts, through)
        qa, qb = np.searchsorted(qts, t0, "right"), np.searchsorted(qts, t0 + horizon_ms, "right")
        seen = qpx[qa:qb] == p
        cap = np.full(len(at_ts), ahead0)
        if seen.any():
            sts = qts[qa:qb][seen]
            # trades in the same ms as a view count as before it: errs toward more queue ahead
            v_s = np.concatenate([[0.0], cum])[np.searchsorted(at_ts, sts, "right")]
            run = np.minimum.accumulate(qqty[qa:qb][seen] + v_s)  # qty_s + V(s), running min
            k = np.searchsorted(sts, at_ts, "right") - 1  # last book view at or before each trade
            cap = np.where(k >= 0, np.minimum(ahead0, run[np.clip(k, 0, None)]), ahead0)
        out["t_capped"][n] = _first(cum >= cap + size, at_ts, through)
    return orders.assign(**out)


def markout_bp(price: np.ndarray, side: str, mid_later: np.ndarray) -> np.ndarray:
    """The maker's gain per fill against the later mid, in bp of our price (+ = maker gains)."""
    sgn = 1 if side == "bid" else -1
    return sgn * (np.asarray(mid_later) - np.asarray(price)) / np.asarray(price) * 1e4


def reach_rates(q: pd.DataFrame, trades: pd.DataFrame, deltas_bp: np.ndarray, start: int, end: int,
                dt_ms: int = 1000) -> np.ndarray:
    """λ(δ): the chance per second-long step that a trade reaches δ bp beyond the mid (capped at 1).

    Steps of dt from `start`: per step, the deepest sell below and the highest buy above the
    step-start mid (trades stamped after the step start, up to its end). A trade exactly at δ
    reaches δ. Averaged over both sides and all steps, per second.
    """
    n = (end - start) // dt_ms
    starts = start + np.arange(n) * dt_ms
    qts = q["ts"].to_numpy()
    i = np.searchsorted(qts, starts, "right") - 1
    mid = np.where(i >= 0, ((q["bid"] + q["ask"]) / 2).to_numpy()[np.clip(i, 0, None)], np.nan)
    ts, px, sg = trades["ts"].to_numpy(), trades["price"].to_numpy(float), trades["sign"].to_numpy()
    step = (ts - start - 1) // dt_ms
    ok = (step >= 0) & (step < n)
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lo, step[ok & (sg < 0)], px[ok & (sg < 0)])
    np.maximum.at(hi, step[ok & (sg > 0)], px[ok & (sg > 0)])
    with np.errstate(invalid="ignore"):
        sell = np.round((mid - lo) / mid * 1e4, 9)
        buy = np.round((hi - mid) / mid * 1e4, 9)
    valid = np.isfinite(mid)
    reach = np.concatenate([sell[valid], buy[valid]])
    reach = np.where(np.isfinite(reach), reach, -np.inf)  # no trade that side: reaches nothing
    d = np.asarray(deltas_bp, dtype=float)
    return (reach[None, :] >= d[:, None]).mean(axis=1) / (dt_ms / 1000)


def fit_intensity(deltas: np.ndarray, rates: np.ndarray) -> tuple[float, float]:
    """A and k in λ(δ) = A·e^(−kδ), by least squares on log λ where λ > 0."""
    d, r = np.asarray(deltas, float), np.asarray(rates, float)
    ok = r > 0
    slope, icept = np.polyfit(d[ok], np.log(r[ok]), 1)
    return float(np.exp(icept)), float(-slope)


def day_blocks(days: list, n_blocks: int) -> list[tuple[list, list]]:
    """Consecutive blocks of days; each block is scored by a fit on the others."""
    parts = np.array_split(np.arange(len(days)), n_blocks)
    return [([days[j] for j in range(len(days)) if j not in set(p)], [days[j] for j in p])
            for p in parts]
