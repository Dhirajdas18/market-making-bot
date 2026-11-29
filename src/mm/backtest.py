"""Days, data preparation and variants for the backtest (topic 4)."""

import datetime as dt
import hashlib
import io
import itertools
import zipfile

import numpy as np
import pandas as pd

from mm import binance, micro, steps, symbols

LATENCIES = (50, 250, 1000)
MAIN_LATENCY = 250
GAMMAS = (0.01, 0.1, 1.0)
FAIRS = ("mid", "micro")
PULLS = (False, True)
SEED_FIT, SEED_CHECK = 20261130, 20261131


def _draw(lo: dt.date, hi: dt.date, per_month: int, seed: int, keep=()) -> list[dt.date]:
    rng, out = np.random.default_rng(seed), list(keep)
    d = lo
    while d <= hi:
        nxt = (d.replace(day=1) + dt.timedelta(32)).replace(day=1)
        days = [d + dt.timedelta(i) for i in range((min(nxt, hi + dt.timedelta(1)) - d).days)]
        have = [x for x in out if x.year == d.year and x.month == d.month]
        pool = [x for x in days if x not in have]
        out += rng.choice(np.array(pool), per_month - len(have), replace=False).tolist()
        d = nxt
    return sorted(out)


def fit_days() -> list[dt.date]:
    """Six days a month in the fit zone: the 16 topic-1 sample days plus 32 seeded."""
    return _draw(*binance.FIT, 6, SEED_FIT, keep=binance.sample_days())


def check_days() -> list[dt.date]:
    """Ten seeded days a month in the check zone (fixed in the pre-registration)."""
    return _draw(*binance.CHECK, 10, SEED_CHECK)


def day_start(day: dt.date) -> int:
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp() * 1000)


def prepare(sym: str, day: dt.date) -> dict:
    """Per-second steps for each latency plus the day's tick; cached. Raw files of days outside
    the topic-1 sample are deleted after reduction (they can be downloaded again)."""
    base = binance.data_dir().parent / "derived" / "steps" / sym
    paths = {lat: base / f"{day}_L{lat}.parquet" for lat in LATENCIES}
    meta = base / f"{day}.tick"
    if all(p.exists() for p in paths.values()) and meta.exists():
        return {"tick": float(meta.read_text()), **{lat: pd.read_parquet(p)
                                                    for lat, p in paths.items()}}
    q, _ = micro.clean(binance.quotes(sym, day))
    t = binance.trades(sym, day)
    tick = symbols.infer_tick(np.concatenate([q["bid"].to_numpy(), q["ask"].to_numpy()]))
    base.mkdir(parents=True, exist_ok=True)
    out = {"tick": tick}
    s0 = day_start(day)
    for lat, p in paths.items():
        out[lat] = steps.reduce_day(q, t, lat, s0, s0 + 86_400_000)
        out[lat].to_parquet(p, index=False)
    meta.write_text(repr(tick))
    if day not in binance.sample_days():
        for kind in ("bookTicker", "trades"):
            (binance.data_dir() / kind / sym / f"{day.isoformat()}.parquet").unlink(missing_ok=True)
    return out


def funding(sym: str, day: dt.date) -> list[tuple[int, float]]:
    """Funding (timestamp ms, rate) on that UTC day, from Binance's monthly fundingRate file."""
    path = binance.data_dir() / "fundingRate" / sym / f"{day:%Y-%m}.parquet"
    if not path.exists():
        url = f"{binance.BASE}/monthly/fundingRate/{sym}/{sym}-fundingRate-{day:%Y-%m}.zip"
        raw = binance._fetch(url)
        want = binance._fetch(url + ".CHECKSUM").decode().split()[0]
        if hashlib.sha256(raw).hexdigest() != want:
            raise ValueError(f"checksum mismatch for {url}")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
    df = pd.read_parquet(path)
    s0 = day_start(day)
    d = df[(df["calc_time"] >= s0) & (df["calc_time"] < s0 + 86_400_000)]
    return list(zip(d["calc_time"].astype(int), d["last_funding_rate"].astype(float),
                    strict=True))


def variants() -> dict[str, dict]:
    return {f"g{g:g}-{f}-{'pull' if p else 'all'}": {"gamma": g, "fair": f, "pull": p}
            for g, f, p in itertools.product(GAMMAS, FAIRS, PULLS)}


# VIP 0 USD-M futures: third-party sources; the official dated page is not machine-readable
MAKER, TAKER = 0.0002, 0.0005
BASE = {"Q": 10, "size_usdt": 100.0, "maker": MAKER, "taker": TAKER, "optimistic": False,
        "warmup": 300}


def params(sym: str, tick: float, A: float, k: float, pull_level: float, **kw) -> dict:
    return {**BASE, "tick": tick, "A": A, "k": k, "pull_level": pull_level, **kw}


def pull_level(sym: str, days: list[dt.date]) -> float:
    """95th percentile of the 60 s realised vol (bp) over the given days."""
    vals = []
    for d in days:
        r = prepare(sym, d)[MAIN_LATENCY]["ret"].to_numpy()
        vals.append(np.sqrt(np.convolve(r**2, np.ones(60))[: len(r)]) * 1e4)
    return float(np.percentile(np.concatenate(vals), 95))
