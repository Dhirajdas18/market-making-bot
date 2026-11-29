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
    """Per estimator: rank correlation with the truth (all rows, and estimates above 0 only), raw
    median ratio and median |log ratio| (estimates above 0), and the held-out miss on ALL rows: a
    log-log map fitted on the other half of the symbols, with months where the estimator gave 0
    guessed at the other half's median truth. The constant guess is that median for every row."""
    a, b = split_halves(df["symbol"], seed)
    out = {}
    for est in ESTIMATORS + ("amihud",):
        x = df[est].to_numpy(float)
        pos = df[df[est] > 0]
        res = {"spearman": float(df[est].rank().corr(df["truth"].rank())),
               "spearman_pos": float(pos[est].rank().corr(pos["truth"].rank())),
               "spearman_vol": float(df[est].rank().corr(df["sigma_d"].rank())),
               "zero_share": float(np.mean(x <= 0))}
        if est != "amihud":
            lr = np.log(pos[est].to_numpy() / pos["truth"].to_numpy())
            res |= {"median_ratio": float(np.exp(np.median(lr))),
                    "median_abs_log": float(np.median(np.abs(lr)))}
        errs = []
        for fit, test in ((a, b), (b, a)):
            f = df[df["symbol"].isin(fit) & (df[est] > 0)]
            t = df[df["symbol"].isin(test)]
            slope, icpt = np.polyfit(np.log(f[est]), np.log(f["truth"]), 1)
            guess = np.log(df.loc[df["symbol"].isin(fit), "truth"].median())
            pred = np.where(t[est] > 0, icpt + slope * np.log(t[est].clip(lower=1e-12)), guess)
            errs.append(np.log(t["truth"]) - pred)
        res["calibrated_median_abs_log"] = float(np.median(np.abs(np.concatenate(errs))))
        out[est] = res
    base = [np.log(df.loc[df["symbol"].isin(t), "truth"])
            - np.log(df.loc[df["symbol"].isin(f), "truth"].median()) for f, t in ((a, b), (b, a))]
    out["constant"] = {"calibrated_median_abs_log": float(np.median(np.abs(np.concatenate(base))))}
    out["truth_vs_vol"] = {"spearman": float(df["truth"].rank().corr(df["sigma_d"].rank()))}
    return out


def fit_sqrt(orders: pd.DataFrame, bins: int = 12, top: int = 3) -> dict:
    """Mean 60 s mid move against single aggressor orders (columns x = Q/ADV, sigma_d, imp in bp,
    + = against the order) over quantile bins of x. Returns the log-log slope over bins with a
    positive mean; Y at a fixed exponent 0.5 by least squares over the `top` largest-x bins (the
    sizes nearest the use); and the power law imp/σ = c·x^b fitted on the positive bins."""
    o = orders[(orders["x"] > 0) & np.isfinite(orders["imp"])]
    q = pd.qcut(o["x"], bins, labels=False, duplicates="drop")
    g = o.groupby(q).agg(x=("x", "mean"), imp=("imp", "mean"), sig=("sigma_d", "mean"))
    g = g.reset_index(drop=True)
    pos = g[g["imp"] > 0]
    slope, c = np.nan, np.nan
    if len(pos) > 2:
        b, a = np.polyfit(np.log(pos["x"]), np.log(pos["imp"] / 1e4 / pos["sig"]), 1)
        slope, c = float(b), float(np.exp(a))
    t = g.tail(top)
    u = t["sig"] * np.sqrt(t["x"])
    y = float(np.sum(t["imp"] / 1e4 * u) / np.sum(u * u))
    return {"slope": slope, "y": y, "power_c": c, "orders": len(o), "x_top": float(t["x"].max()),
            "bins": g}


# ---- the NSE lake --------------------------------------------------------------------------------

def lake_dir() -> Path:
    if "MM_LAKE_DIR" not in os.environ:
        raise SystemExit("set MM_LAKE_DIR to the daily NSE data folder (cm/, universe.parquet)")
    return Path(os.environ["MM_LAKE_DIR"])


def symbol_map(lake: Path) -> dict[str, str]:
    """Old NSE symbol -> latest, following chains (A->B->C gives A->C), from NSE's own
    symbolchange.csv kept in the lake; the lake's rank table uses the latest symbols."""
    df = pd.read_csv(lake / "_ref" / "symbolchange.csv", encoding="latin-1")
    df.columns = df.columns.str.strip()
    df["eff"] = pd.to_datetime(df["EFFECTIVE DATE"].str.strip(), format="%d-%b-%Y",
                               errors="coerce")
    df = df.sort_values("eff")
    m = {o: n for o, n in zip(df["OLD SYMBOL"].str.strip(), df["NEW SYMBOL"].str.strip(),
                              strict=True) if o != n}

    def resolve(x):
        seen = set()
        while x in m and x not in seen:
            seen.add(x)
            x = m[x]
        return x

    return {k: resolve(k) for k in m}


def nse_bars(lake: Path | None = None) -> pd.DataFrame:
    """Raw daily OHLC and traded value from the EQ bhavcopies up to LAKE_END, symbols mapped to
    their latest name. `action` marks days whose official previous close differs from the last
    close by over 1% (a split, bonus or other adjustment on that day)."""
    lake = lake or lake_dir()
    files = sorted(p for p in (lake / "cm").glob("*.parquet") if p.stem <= LAKE_END)
    cols = ["date", "symbol", "series", "isin", "high", "low", "close", "prev_close", "turnover"]
    cm = pd.concat([pd.read_parquet(p, columns=cols) for p in files])
    cm = cm[(cm["series"] == "EQ") & ~cm["isin"].astype(str).str.startswith("INF")]
    mp = symbol_map(lake)
    cm = cm.assign(symbol=cm["symbol"].map(lambda x: mp.get(x, x)))
    # a rename day can list both symbols: keep the more traded row
    cm = cm.sort_values("turnover").drop_duplicates(["date", "symbol"], keep="last")
    cm = cm.sort_values(["symbol", "date"]).rename(columns={"turnover": "value"})
    last = cm.groupby("symbol")["close"].shift()
    cm["action"] = (cm["prev_close"] / last - 1).abs() > 0.01
    return cm[["date", "symbol", "high", "low", "close", "value", "action"]].reset_index(drop=True)


def nse_costs(bars: pd.DataFrame, universe: pd.DataFrame, orders=(1e5, 1e6), y: float = 1.0,
              power: tuple[float, float] | None = None) -> pd.DataFrame:
    """Per stock-month for the top 200 by the lake's rank on the previous month's last ranked day
    (the rank uses past turnover only): each estimator (bp), Amihud, σ_d, ADV, and the impact (bp)
    of each order size, from the square-root law with constant y, and when `power` = (c, b) is
    given also from impact = c·σ·(Q/ADV)^b. Stock-months with an action day are left out."""
    universe = universe[universe["date"] <= LAKE_END]
    bars = bars[bars["date"] <= LAKE_END]
    last = universe.groupby(universe["date"].dt.to_period("M"))["date"].max()
    members = universe[universe["date"].isin(last) & (universe["rank"] <= 200)]
    bars = bars.assign(month=bars["date"].dt.to_period("M"))
    if "action" not in bars:
        bars = bars.assign(action=False)
    groups = dict(tuple(bars.groupby(["symbol", "month"])))
    rows, dropped = [], {"no_bars": 0, "short": 0, "action": 0}
    for _, m in members.iterrows():
        month = m["date"].to_period("M") + 1
        if month > pd.Period(LAKE_END, "M"):
            continue
        g = groups.get((m["symbol"], month))
        if g is None:
            dropped["no_bars"] += 1
            continue
        if len(g) < 10:
            dropped["short"] += 1
            continue
        if g["action"].any():
            dropped["action"] += 1
            continue
        e = month_estimates(g.sort_values("date"))
        for q in orders:
            x = q / e["adv"]
            e[f"impact_{int(q)}"] = 1e4 * y * e["sigma_d"] * np.sqrt(x)
            if power:
                e[f"impact_pow_{int(q)}"] = 1e4 * power[0] * e["sigma_d"] * x ** power[1]
        rows.append({"symbol": m["symbol"], "month": str(month), "rank": int(m["rank"]), **e})
    out = pd.DataFrame(rows)
    out.attrs["dropped"] = dropped
    return out
