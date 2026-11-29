"""Binance USD-M futures public files (data.binance.vision): download, verify, store, read.

Files are checked against Binance's published SHA-256 before use, converted to parquet under
MM_DATA_DIR/<kind>/<SYMBOL>/<day>.parquet, and the zip is deleted. Nothing here is committed.
"""

import datetime as dt
import hashlib
import io
import os
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://data.binance.vision/data/futures/um"
FIT = (dt.date(2023, 5, 16), dt.date(2023, 12, 31))  # bookTicker starts 2023-05-16
CHECK = (dt.date(2024, 1, 1), dt.date(2024, 3, 30))  # bookTicker ends 2024-03-30
SEED = 20261129
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


def data_dir() -> Path:
    return Path(os.environ.get("MM_DATA_DIR", "data/binance"))


def _fetch(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise FileNotFoundError(url) from e
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def _url(kind: str, symbol: str, period: str) -> str:
    if kind == "klines-1d":  # monthly file of daily bars; period = "YYYY-MM"
        return f"{BASE}/monthly/klines/{symbol}/1d/{symbol}-1d-{period}.zip"
    return f"{BASE}/daily/{kind}/{symbol}/{symbol}-{kind}-{period}.zip"


def _parse(kind: str, raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        text = z.read(z.namelist()[0])
    if kind == "bookTicker":
        df = pd.read_csv(io.BytesIO(text), engine="pyarrow")
        df = df.rename(columns={"transaction_time": "ts", "best_bid_price": "bid",
                                "best_bid_qty": "bid_qty", "best_ask_price": "ask",
                                "best_ask_qty": "ask_qty"})
        df = df[["ts", "update_id", "bid", "bid_qty", "ask", "ask_qty"]]
        return df.sort_values(["ts", "update_id"], kind="stable").reset_index(drop=True)
    if kind == "trades":
        df = pd.read_csv(io.BytesIO(text), engine="pyarrow")
        sign = np.where(df["is_buyer_maker"].astype(str).str.lower() == "true", -1, 1)
        out = pd.DataFrame({"ts": df["time"], "price": df["price"], "qty": df["qty"],
                            "sign": sign.astype("int8")})
        return out.sort_values(["ts"], kind="stable").reset_index(drop=True)
    if kind == "klines-1d":
        has_header = not text[:1].isdigit()
        df = pd.read_csv(io.BytesIO(text), header=0 if has_header else None)
        df.columns = KLINE_COLS
        df["day"] = pd.to_datetime(df["open_time"], unit="ms").dt.date.astype(str)
        return df[["day", "open", "high", "low", "close", "volume", "quote_volume", "count"]]
    raise ValueError(f"unknown kind {kind!r}")


def download(kind: str, symbol: str, day: dt.date | str) -> Path:
    """Fetch one file (cached), verify its checksum, store it as parquet and return the path."""
    period = day if isinstance(day, str) else day.isoformat()
    out = data_dir() / kind / symbol / f"{period}.parquet"
    if out.exists():
        return out
    url = _url(kind, symbol, period)
    raw = _fetch(url)
    want = _fetch(url + ".CHECKSUM").decode().split()[0]
    if hashlib.sha256(raw).hexdigest() != want:
        raise ValueError(f"checksum mismatch for {url}")
    df = _parse(kind, raw)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.rename(out)  # never leave a half-written parquet behind
    return out


def quotes(symbol: str, day: dt.date) -> pd.DataFrame:
    """Every best bid/ask change: ts (ms, engine time), update_id, bid, bid_qty, ask, ask_qty."""
    return pd.read_parquet(download("bookTicker", symbol, day))


def trades(symbol: str, day: dt.date) -> pd.DataFrame:
    """Every trade: ts (ms), price, qty, sign (+1 buyer took the ask, −1 seller hit the bid)."""
    return pd.read_parquet(download("trades", symbol, day))


def daily_bars(symbol: str, month: str) -> pd.DataFrame:
    """Daily bars for one month ("YYYY-MM")."""
    return pd.read_parquet(download("klines-1d", symbol, month))


def sample_days(seed: int = SEED) -> list[dt.date]:
    """Two seeded days per calendar month of the fit zone (16 days)."""
    rng = np.random.default_rng(seed)
    out = []
    for month in range(FIT[0].month, FIT[1].month + 1):
        first = max(FIT[0], dt.date(2023, month, 1))
        nxt = dt.date(2023, month + 1, 1) if month < 12 else dt.date(2024, 1, 1)
        last = nxt - dt.timedelta(1)
        days = [first + dt.timedelta(i) for i in range((last - first).days + 1)]
        out += sorted(rng.choice(np.array(days), size=2, replace=False).tolist())
    return out
