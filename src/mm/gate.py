"""The luck gate from the deflated-Sharpe repo (Bailey & López de Prado), ported for daily P&L.

Pass when the chosen variant's daily Sharpe is above its own standard error × Φ⁻¹(0.95^(1/N)),
N = every variant tried. Beside it the deflated Sharpe ratio (DSR).
"""

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

EULER = 0.5772156649
N = NormalDist()


def moments(r) -> tuple[float, int, float, float]:
    """(daily Sharpe, count, skew, kurtosis); kurtosis plain (normal = 3)."""
    x = np.asarray(r, float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        raise ValueError(f"need at least 3 returns, got {len(x)}")
    sd = x.std(ddof=1)
    if sd == 0:
        raise ValueError("returns are constant: Sharpe ratio undefined")
    d = x - x.mean()
    m2 = (d**2).mean()
    skew, kurt = (d**3).mean() / m2**1.5, (d**4).mean() / m2**2
    return float(x.mean() / sd), len(x), float(skew), float(kurt)


def sr_se(r) -> float:
    sr, n, g3, g4 = moments(r)
    return math.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr**2) / (n - 1))


def quantile_bar(n_trials: int, sd: float, q: float = 0.95) -> float:
    return sd * N.inv_cdf(q ** (1 / max(n_trials, 1)))


def expected_max(n_trials: int, sd: float) -> float:
    if n_trials <= 1:
        return 0.0
    return sd * ((1 - EULER) * N.inv_cdf(1 - 1 / n_trials)
                 + EULER * N.inv_cdf(1 - 1 / (n_trials * math.e)))


def psr(r, sr_star: float = 0.0) -> float:
    sr, n, g3, g4 = moments(r)
    return N.cdf((sr - sr_star) * math.sqrt(n - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2))


def dsr(r, trial_srs) -> float:
    t = np.asarray(trial_srs, float)
    return psr(r, expected_max(len(t), float(t.std(ddof=1)) if len(t) > 1 else 0.0))


def gate(daily: pd.DataFrame) -> dict:
    """`daily`: one column per variant tried (P&L per day, any unit). Judges the best Sharpe."""
    srs = daily.mean() / daily.std()
    chosen = str(srs.idxmax())
    r = daily[chosen].dropna()
    sr = float(srs[chosen])
    bar = quantile_bar(daily.shape[1], sr_se(r))
    return {"chosen": chosen, "n_tries": daily.shape[1], "days": len(r), "sharpe_daily": sr,
            "bar_daily": bar, "pass": bool(sr > bar), "dsr": dsr(r, srs.to_numpy())}
