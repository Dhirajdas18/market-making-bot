"""Which symbols: BTCUSDT and ETHUSDT, plus one thinner perpetual picked by a rule fixed in advance.

The rule: among the 30 USD-M perpetuals (after the two majors) with the most quote volume over the
fit zone, the one with the widest median daily time-weighted quoted spread in basis points, over
the first four sample days. Candidates come from Binance's own bookTicker file listing, so symbols
delisted since 2023 are included.

A first rule (the most-traded symbol quoting at 2 ticks or more) found none: with the tick sizes
measured correctly, every liquid perpetual quotes at 1 tick almost all the time (`mm report micro`
prints the count).
"""

import re
import urllib.parse
from collections.abc import Callable

import numpy as np
import pandas as pd

from mm import binance

MAJORS = ("BTCUSDT", "ETHUSDT")
TOP = 30
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"


def listed(kind: str = "bookTicker") -> list[str]:
    """Symbols with a daily `kind` folder on data.binance.vision."""
    prefix = f"data/futures/um/daily/{kind}/"
    out, marker = [], ""
    while True:
        q = urllib.parse.urlencode({"delimiter": "/", "prefix": prefix, "marker": marker})
        xml = binance._fetch(f"{S3}?{q}").decode()
        names = re.findall(r"<Prefix>" + re.escape(prefix) + r"([^/<]+)/</Prefix>", xml)
        out += names
        if "<IsTruncated>true</IsTruncated>" not in xml or not names:
            return sorted(set(out))
        marker = prefix + names[-1] + "/"


def infer_tick(prices: np.ndarray, share: float = 0.999) -> float:
    """The price grid step: the coarsest multiple of the GCD of price changes that still holds
    at least `share` of the prices (on a 1e-8 grid).

    The smallest change alone is wrong when quotes rarely sit on neighbouring levels; the raw GCD
    is wrong when a handful of tiny off-grid quotes appear (BTCUSDT, a few per day in late 2023).
    """
    units = np.rint(np.asarray(prices, dtype=float) * 1e8).astype(np.int64)
    g = int(np.gcd.reduce(np.diff(np.unique(units))))
    best = g
    for m in (2, 5, 10, 20, 50, 100, 200, 500, 1000):
        if np.mean(units % (g * m) == 0) >= share:  # exchange grids start at zero
            best = g * m
    return float(round(best / 1e8, 8))


def rank_by_volume(bars: dict[str, pd.DataFrame]) -> list[str]:
    """Symbols ordered by quote volume summed over the fit zone, largest first."""
    lo, hi = (d.isoformat() for d in binance.FIT)
    vol = {s: b.loc[(b["day"] >= lo) & (b["day"] <= hi), "quote_volume"].sum()
           for s, b in bars.items()}
    return sorted(vol, key=lambda s: -vol[s])


def pick_wide(ranked: list[str], median_bp: Callable[[str], float],
              top: int = TOP) -> tuple[str, list[dict]]:
    """Among the `top` most-traded non-major symbols, the one with the widest median spread (bp)."""
    tried = [{"symbol": s, "median_bp": median_bp(s)}
             for s in [s for s in ranked if s not in MAJORS][:top]]
    ok = [t for t in tried if t["median_bp"] == t["median_bp"]]  # skip symbols with no data
    return max(ok, key=lambda t: t["median_bp"])["symbol"], tried
