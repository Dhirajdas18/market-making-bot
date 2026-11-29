import numpy as np
import pytest

from mm import sim

PAPER = {  # Avellaneda-Stoikov 2008, Tables 1-3 (1000 simulations each)
    (0.1, "inventory"): (1.49, 65.0, 6.6, 0.08, 2.9),
    (0.1, "symmetric"): (1.49, 68.4, 12.7, 0.26, 8.4),
    (0.01, "inventory"): (1.35, 68.6, 8.7, 0.12, 5.1),
    (0.01, "symmetric"): (1.35, 68.8, 12.8, 0.09, 8.7),
    (1.0, "inventory"): (3.02, 31.4, 5.0, 0.02, 1.7),
    (1.0, "symmetric"): (3.02, 44.0, 11.0, 0.00, 5.1),
}
N = 10_000


@pytest.fixture(scope="module")
def runs():
    out = {}
    for (gamma, strat) in PAPER:
        p = dict(sim.PAPER, gamma=gamma)
        u = np.random.default_rng(1).random((sim.steps(p), N, 3))
        out[(gamma, strat)] = sim.simulate(strat, p, u)
    return out


@pytest.mark.parametrize("key", list(PAPER))
def test_reproduces_paper_tables(runs, key):
    spread, profit, sd_profit, _, sd_q = PAPER[key]
    r = runs[key]
    se = np.sqrt(sd_profit**2 / 1000 + r["profit"].std() ** 2 / N)
    # quotes are set at t = 0..T-dt, so the mean time left is 0.5025, not 0.5: +γσ²·0.0025
    assert r["spread"] == pytest.approx(spread, abs=0.015)
    assert abs(r["profit"].mean() - profit) < 3 * se
    assert r["profit"].std() == pytest.approx(sd_profit, rel=0.15)
    assert r["final_q"].std() == pytest.approx(sd_q, rel=0.15)


def test_inventory_strategy_has_less_risk_than_symmetric(runs):
    for g in (0.01, 0.1, 1.0):
        assert runs[(g, "inventory")]["profit"].std() < runs[(g, "symmetric")]["profit"].std()


def test_glft_keeps_inventory_inside_its_limit():
    p = dict(sim.PAPER, gamma=0.1, q_max=3)
    r = sim.simulate("glft", p, np.random.default_rng(2).random((sim.steps(p), 500, 3)))
    assert np.abs(r["q_path_max"]).max() <= 3


def test_symmetric_fill_count_matches_intensity(runs):
    # constant half-spread d on each side: expected fills per path = 2·A·e^(−k·d)·T
    r = runs[(0.1, "symmetric")]
    d = r["spread"] / 2
    want = 2 * sim.PAPER["A"] * np.exp(-sim.PAPER["k"] * d) * sim.PAPER["T"]
    assert r["fills"].mean() == pytest.approx(want, rel=0.02)
