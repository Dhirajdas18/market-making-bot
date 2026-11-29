"""A simulated market with known truth (Avellaneda–Stoikov 2008, section 4).

Each step of length dt: the strategy sets its bid and ask from the state; the ask is hit with
probability A·e^(−k·δa)·dt and the bid with A·e^(−k·δb)·dt (δ = distance from the mid); then the mid
moves ±σ√dt with probability ½. Profit = cash + q_T·s_T. Randomness comes in as uniforms of shape
(steps, paths, 3), so numpy and the lab's mulberry32 run the same steps.
"""

import numpy as np

from mm import quoting

PAPER = {"s0": 100.0, "T": 1.0, "sigma": 2.0, "dt": 0.005, "k": 1.5, "A": 140.0, "gamma": 0.1,
         "q_max": 10}
STRATEGIES = ("inventory", "symmetric", "glft")


def steps(p: dict) -> int:
    return int(round(p["T"] / p["dt"]))


def mulberry32(seed: int, n: int) -> np.ndarray:
    """The lab's random numbers (mulberry32), bit for bit, as floats in [0, 1)."""
    a, out, m = seed & 0xFFFFFFFF, np.empty(n), 0xFFFFFFFF
    for i in range(n):
        a = (a + 0x6D2B79F5) & m
        t = ((a ^ (a >> 15)) * (a | 1)) & m
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & m)) & m) ^ t
        out[i] = ((t ^ (t >> 14)) & m) / 4294967296
    return out


def avg_as_spread(p: dict) -> float:
    """The AS spread averaged over the steps (the symmetric strategy quotes this, centred)."""
    taus = p["T"] - np.arange(steps(p)) * p["dt"]
    return float(np.mean(quoting.as_spread(p["gamma"], p["sigma"], taus, p["k"])))


def simulate(strategy: str, p: dict, uniforms: np.ndarray) -> dict:
    n_steps, n = uniforms.shape[:2]
    s = np.full(n, p["s0"])
    q = np.zeros(n, dtype=int)
    cash = np.zeros(n)
    fills = np.zeros(n, dtype=int)
    q_hi = np.zeros(n, dtype=int)
    spreads, path = [], {"s": [], "bid": [], "ask": [], "q": []}
    half_sym = avg_as_spread(p) / 2
    Q = p["q_max"]
    for i in range(n_steps):
        tau = p["T"] - i * p["dt"]
        if strategy == "inventory":
            bid, ask = quoting.as_quotes(s, q, p["gamma"], p["sigma"], tau, p["k"])
        elif strategy == "symmetric":
            bid, ask = s - half_sym, s + half_sym
        elif strategy == "glft":
            db, da = quoting.glft_exact(Q, p["gamma"], p["sigma"], p["A"], p["k"], tau)
            bid, ask = s - db[q + Q], s + da[q + Q]
        else:
            raise ValueError(f"unknown strategy {strategy!r}")
        both = np.isfinite(bid) & np.isfinite(ask)
        spreads.append(np.mean((ask - bid)[both]) if both.any() else np.nan)
        lam_a = p["A"] * np.exp(-p["k"] * (ask - s))
        lam_b = p["A"] * np.exp(-p["k"] * (s - bid))
        hit_a = uniforms[i, :, 1] < lam_a * p["dt"]
        hit_b = uniforms[i, :, 2] < lam_b * p["dt"]
        cash += np.where(hit_a, ask, 0.0) - np.where(hit_b, bid, 0.0)
        q += hit_b.astype(int) - hit_a.astype(int)
        fills += hit_a.astype(int) + hit_b.astype(int)
        q_hi = np.maximum(q_hi, np.abs(q))
        for key, val in (("s", s), ("bid", bid), ("ask", ask), ("q", q)):
            path[key].append(float(val[0]))
        s = s + np.where(uniforms[i, :, 0] < 0.5, 1.0, -1.0) * p["sigma"] * np.sqrt(p["dt"])
    return {"profit": cash + q * s, "final_q": q, "fills": fills, "q_path_max": q_hi,
            "spread": float(np.nanmean(spreads)), "path": path}
