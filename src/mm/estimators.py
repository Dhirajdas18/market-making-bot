"""Trading costs from daily bars only: Roll (1984), Corwin–Schultz (2012), Abdi–Ranaldo (2017),
Amihud (2002), and the square-root impact law. Spreads are proportional (0.001 = 10 bp); inputs are
arrays of consecutive trading days, oldest first."""

import numpy as np

K_CS = 3 - 2 * np.sqrt(2)


def roll(close) -> float:
    """2·√(−cov(Δp_t, Δp_{t−1})) on log closes; 0 when the covariance is positive."""
    d = np.diff(np.log(np.asarray(close, float)))
    if len(d) < 3:
        return np.nan
    c = np.cov(d[1:], d[:-1])[0, 1]
    return float(2 * np.sqrt(-c)) if c < 0 else 0.0


def corwin_schultz(high, low, close, gap_adjust: bool = True) -> np.ndarray:
    """Two-day estimates for days (t, t+1), one per pair, negatives set to 0. Day t+1's high and
    low are shifted by any overnight gap beyond day t's close (the paper's adjustment)."""
    h, lo, c = (np.asarray(x, float) for x in (high, low, close))
    h1, l1 = h[1:].copy(), lo[1:].copy()
    up = np.maximum(l1 - c[:-1], 0)  # the whole next day traded above today's close
    dn = np.maximum(c[:-1] - h1, 0)  # ... or below it
    if gap_adjust:
        h1, l1 = h1 - up + dn, l1 - up + dn
    beta = np.log(h[:-1] / lo[:-1]) ** 2 + np.log(h1 / l1) ** 2
    gamma = np.log(np.maximum(h[:-1], h1) / np.minimum(lo[:-1], l1)) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / K_CS - np.sqrt(gamma / K_CS)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return np.maximum(s, 0.0)


def abdi_ranaldo(high, low, close) -> float:
    """2·√(E[(c_t − η_t)(c_t − η_{t+1})]) with c the log close and η the log mid-range
    (mean of log high and log low); 0 when the mean product is negative."""
    h, lo, c = (np.log(np.asarray(x, float)) for x in (high, low, close))
    eta = (h + lo) / 2
    m = np.mean((c[:-1] - eta[:-1]) * (c[:-1] - eta[1:]))
    return float(2 * np.sqrt(m)) if m > 0 else 0.0


def amihud(close, volume_value) -> float:
    """Mean |daily log return| per unit of traded value (illiquidity, not a spread)."""
    r = np.abs(np.diff(np.log(np.asarray(close, float))))
    v = np.asarray(volume_value, float)[1:]
    ok = v > 0
    return float(np.mean(r[ok] / v[ok])) if ok.any() else np.nan


def sqrt_impact(sigma_d, q, adv, y: float):
    """Price impact as a fraction of price: Y·σ_daily·√(Q/ADV)."""
    return y * np.asarray(sigma_d, float) * np.sqrt(np.asarray(q, float) / np.asarray(adv, float))
