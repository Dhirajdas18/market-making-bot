"""The spread cross-section: true daily quoted spreads for many Binance symbols, to score the
daily-bar estimators against. Raw quote files are deleted once a day is reduced to one row."""

import datetime as dt
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from mm import binance, estimators, micro, symbols

SEED = 20261201
MONTHS = ("2023-10", "2024-02")
N_SYMBOLS = 60
DAYS_PER_MONTH = 6


def derived() -> Path:
    return binance.data_dir().parent / "derived"


def _bars(sym: str, month: str) -> pd.DataFrame | None:
    try:
        return binance.daily_bars(sym, month)
    except FileNotFoundError:
        return None


def pick_symbols(n: int = N_SYMBOLS, seed: int = SEED) -> list[str]:
    """Symbols with daily bars in both months, ranked by October 2023 quote volume; n of them spread
    evenly over the ranks from a seeded start."""
    cands = symbols.listed("bookTicker")
    with ThreadPoolExecutor(8) as ex:
        bars = dict(zip(cands, ex.map(lambda s: [_bars(s, m) for m in MONTHS], cands), strict=True))
    ok = {s: b[0] for s, b in bars.items() if all(x is not None and len(x) >= 20 for x in b)}
    ranked = sorted(ok, key=lambda s: -float(ok[s]["quote_volume"].sum()))
    step = len(ranked) / n
    start = np.random.default_rng(seed).uniform(0, step)
    return [ranked[int(start + i * step)] for i in range(n)]


def sample_days(month: str, k: int, rng: np.random.Generator) -> list[dt.date]:
    first = dt.date.fromisoformat(month + "-01")
    nxt = (first + dt.timedelta(32)).replace(day=1)
    days = np.array([first + dt.timedelta(i) for i in range((nxt - first).days)])
    return sorted(rng.choice(days, size=k, replace=False).tolist())


def true_spread_day(sym: str, day: dt.date) -> dict | None:
    """Time-weighted quoted spread (bp of mid) for one day, cached as json; None if no file."""
    out = derived() / "spread" / sym / f"{day.isoformat()}.json"
    if out.exists():
        return json.loads(out.read_text())
    raw = binance.data_dir() / "bookTicker" / sym / f"{day.isoformat()}.parquet"
    try:
        q, dropped = micro.clean(binance.quotes(sym, day))
    except FileNotFoundError:
        return None
    end = int(pd.Timestamp(day, tz="UTC").value // 10**6) + 86_400_000
    qt = micro.quoted(q)
    row = {"symbol": sym, "day": day.isoformat(), "n": len(qt), "dropped": dropped,
           "spread_bp": micro.time_weighted(qt["spread_bp"].to_numpy(), qt["ts"].to_numpy(), end)
           if len(qt) else float("nan")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row))
    raw.unlink(missing_ok=True)
    return row


def plan(seed: int = SEED) -> list[tuple[str, dt.date]]:
    rng = np.random.default_rng(seed + 1)
    syms = pick_symbols(seed=seed)
    return [(s, d) for s in syms for m in MONTHS for d in sample_days(m, DAYS_PER_MONTH, rng)]


def _job(j):
    return true_spread_day(*j)


def cross_section(workers: int = 8) -> pd.DataFrame:
    """All planned symbol-days' true spreads (downloads what is missing; parsing is CPU-bound, so
    processes, not threads)."""
    jobs = plan()
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_job, jobs))
    return pd.DataFrame([r for r in rows if r])


# ---- scoring the estimators -------------------------------------------------------------------

ESTIMATORS = ("roll", "cs", "ar")
LAKE_END = "2025-11-26"  # the reference model's holdout starts after this; never read past it


def month_estimates(bars: pd.DataFrame) -> dict:
    """Spread estimates (bp) and Amihud from one month of daily bars with columns high, low, close,
    value (traded value), oldest first."""
    h, lo, c, v = (bars[k].to_numpy(float) for k in ("high", "low", "close", "value"))
    r = np.diff(np.log(c))
    return {"roll": 1e4 * estimators.roll(c),
            "cs": 1e4 * float(np.mean(estimators.corwin_schultz(h, lo, c))),
            "ar": 1e4 * estimators.abdi_ranaldo(h, lo, c),
            "amihud": estimators.amihud(c, v), "sigma_d": float(np.std(r, ddof=1)),
            "adv": float(np.median(v)), "days": len(c)}


def binance_months(truth: pd.DataFrame) -> pd.DataFrame:
    """One row per symbol-month: true spread (mean of the sampled days, and their spread) beside
    the estimates from that month's daily bars."""
    truth = truth.assign(month=truth["day"].str[:7])
    rows = []
    for (sym, month), g in truth.groupby(["symbol", "month"]):
        b = binance.daily_bars(sym, month).rename(columns={"quote_volume": "value"})
        rows.append({"symbol": sym, "month": month, "truth": g["spread_bp"].mean(),
                     "truth_sd": g["spread_bp"].std(ddof=1), "truth_days": len(g),
                     **month_estimates(b)})
    return pd.DataFrame(rows)


def split_halves(syms, seed: int = SEED) -> tuple[set, set]:
    s = sorted(set(syms))
    perm = np.random.default_rng(seed).permutation(len(s))
    a = {s[i] for i in perm[: len(s) // 2]}
    return a, set(s) - a


def score(df: pd.DataFrame, seed: int = SEED) -> dict:
    """Per estimator: rank correlation with the truth, raw median ratio and median |log ratio|, and
    the same after a log-log calibration fitted on the other half of the symbols."""
    a, b = split_halves(df["symbol"], seed)
    out = {}
    for est in ESTIMATORS + ("amihud",):
        x = df[est].to_numpy(float)
        res = {"spearman": float(df[est].rank().corr(df["truth"].rank())),
               "spearman_vol": float(df[est].rank().corr(df["sigma_d"].rank())),
               "zero_share": float(np.mean(x <= 0))}
        if est != "amihud":
            ok = x > 0
            lr = np.log(x[ok] / df["truth"].to_numpy()[ok])
            res |= {"median_ratio": float(np.exp(np.median(lr))),
                    "median_abs_log": float(np.median(np.abs(lr)))}
        errs = []
        for fit, test in ((a, b), (b, a)):
            f = df[df["symbol"].isin(fit) & (df[est] > 0)]
            t = df[df["symbol"].isin(test) & (df[est] > 0)]
            slope, icpt = np.polyfit(np.log(f[est]), np.log(f["truth"]), 1)
            errs.append(np.log(t["truth"]) - (icpt + slope * np.log(t[est])))
        res["calibrated_median_abs_log"] = float(np.median(np.abs(np.concatenate(errs))))
        out[est] = res
    # the bar to beat: guess every symbol-month at the other half's median true spread
    base = [np.log(df.loc[df["symbol"].isin(t), "truth"])
            - np.log(df.loc[df["symbol"].isin(f), "truth"].median()) for f, t in ((a, b), (b, a))]
    out["constant"] = {"calibrated_median_abs_log": float(np.median(np.abs(np.concatenate(base))))}
    out["truth_vs_vol"] = {"spearman": float(df["truth"].rank().corr(df["sigma_d"].rank()))}
    return out


def fit_sqrt(orders: pd.DataFrame, bins: int = 12) -> dict:
    """Square-root law on aggressor orders: columns x (Q/ADV), sigma_d, imp (bp, + = against the
    order). Log-log slope of mean impact on x over quantile bins, and Y at slope 0.5."""
    o = orders[(orders["x"] > 0) & np.isfinite(orders["imp"])]
    q = pd.qcut(o["x"], bins, labels=False, duplicates="drop")
    g = o.groupby(q).agg(x=("x", "mean"), imp=("imp", "mean"), sig=("sigma_d", "mean"))
    pos = g[g["imp"] > 0]
    slope = float(np.polyfit(np.log(pos["x"]), np.log(pos["imp"]), 1)[0]) if len(pos) > 2 \
        else np.nan
    y = float(o["imp"].mean() / 1e4 / np.mean(o["sigma_d"] * np.sqrt(o["x"])))
    return {"slope": slope, "y": y, "orders": len(o), "bins": g.reset_index(drop=True)}


# ---- the NSE lake --------------------------------------------------------------------------------

def lake_dir() -> Path:
    if "MM_LAKE_DIR" not in os.environ:
        raise SystemExit("set MM_LAKE_DIR to the daily NSE data folder (cm/, universe.parquet)")
    return Path(os.environ["MM_LAKE_DIR"])


def nse_bars(lake: Path | None = None) -> pd.DataFrame:
    """Adjusted daily OHLC (no split jumps in the ratios) with raw traded value from the EQ
    bhavcopies, up to LAKE_END."""
    lake = lake or lake_dir()
    adj = pd.read_parquet(lake / "prices_adj.parquet", columns=["date", "symbol", "high", "low",
                                                                "close"])
    adj = adj[adj["date"] <= LAKE_END]
    files = sorted(p for p in (lake / "cm").glob("*.parquet") if p.stem <= LAKE_END)
    cm = pd.concat([pd.read_parquet(p, columns=["date", "symbol", "series", "turnover"])
                    for p in files])
    cm = cm[cm["series"] == "EQ"].drop(columns="series").rename(columns={"turnover": "value"})
    return adj.merge(cm, on=["date", "symbol"], how="inner")


def nse_costs(bars: pd.DataFrame, universe: pd.DataFrame, orders=(1e5, 1e6), y: float = 1.0
              ) -> pd.DataFrame:
    """Per stock-month for the top 200 by the lake's rank on the month's last ranked day: each
    estimator (bp), Amihud, σ_d, ADV, and the square-root impact (bp) of each order size."""
    universe = universe[universe["date"] <= LAKE_END]
    last = universe.groupby(universe["date"].dt.to_period("M"))["date"].max()
    members = universe[universe["date"].isin(last) & (universe["rank"] <= 200)]
    bars = bars.assign(month=bars["date"].dt.to_period("M"))
    groups = dict(tuple(bars.groupby(["symbol", "month"])))
    rows = []
    for _, m in members.iterrows():
        g = groups.get((m["symbol"], m["date"].to_period("M")))
        if g is None or len(g) < 10:
            continue
        e = month_estimates(g.sort_values("date"))
        for q in orders:
            imp = estimators.sqrt_impact(e["sigma_d"], q, e["adv"], y)
            e[f"impact_{int(q)}"] = 1e4 * float(imp)
        rows.append({"symbol": m["symbol"], "month": str(m["date"].to_period("M")),
                     "rank": int(m["rank"]), **e})
    return pd.DataFrame(rows)
