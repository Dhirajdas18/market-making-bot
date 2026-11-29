"""Optimal quotes: Avellaneda–Stoikov (2008) and Guéant–Lehalle–Fernandez-Tapia (2013).

Both assume the mid follows a Brownian motion with volatility sigma (price units per √time) and that
a quote at distance δ from the mid is hit at rate A·e^(−kδ). gamma is the market maker's risk
aversion. Distances and prices are in price units; time in the model's units.
"""

import numpy as np


def reservation(s, q, gamma, sigma, tau):
    """AS reservation price: the mid shifted against the inventory, s − q·γ·σ²·τ."""
    return s - q * gamma * sigma**2 * tau


def as_spread(gamma, sigma, tau, k):
    """AS total spread around the reservation price: γσ²τ + (2/γ)·ln(1 + γ/k)."""
    return gamma * sigma**2 * tau + 2 / gamma * np.log1p(gamma / k)


def as_quotes(s, q, gamma, sigma, tau, k):
    """AS bid and ask: reservation price ∓ half the spread."""
    r = reservation(s, q, gamma, sigma, tau)
    half = as_spread(gamma, sigma, tau, k) / 2
    return r - half, r + half


def glft_exact(q_max: int, gamma, sigma, A, k, tau) -> tuple[np.ndarray, np.ndarray]:
    """GLFT optimal bid and ask distances from the mid for q = −Q..Q, with τ left to the horizon.

    v = exp(−M·τ)·1, M tridiagonal (diagonal α·q², off-diagonal −η); no bid at +Q, no ask at −Q.
    """
    q = np.arange(-q_max, q_max + 1)
    alpha = k * gamma * sigma**2 / 2
    eta = A * (1 + gamma / k) ** -(1 + k / gamma)
    m = np.diag(alpha * q.astype(float) ** 2) - eta * (np.eye(len(q), k=1) + np.eye(len(q), k=-1))
    lam, vec = np.linalg.eigh(m)
    v = vec @ (np.exp(-(lam - lam.min()) * tau) * (vec.T @ np.ones(len(q))))  # scaled: ratios only
    base = np.log1p(gamma / k) / gamma
    lv = np.log(v)
    bid = np.full(len(q), np.inf)
    ask = np.full(len(q), np.inf)
    bid[:-1] = (lv[:-1] - lv[1:]) / k + base
    ask[1:] = (lv[1:] - lv[:-1]) / k + base
    return bid, ask


def glft_approx(q, gamma, sigma, A, k):
    """GLFT closed-form approximation (long horizon, small inventory)."""
    c1 = np.log1p(gamma / k) / gamma
    c2 = np.sqrt(gamma / (2 * A * k) * (1 + gamma / k) ** (1 + k / gamma))
    return c1 + (2 * q + 1) / 2 * sigma * c2, c1 - (2 * q - 1) / 2 * sigma * c2
