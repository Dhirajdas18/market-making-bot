import numpy as np
import pytest

from mm import quoting

PAPER = {"sigma": 2.0, "k": 1.5, "A": 140.0, "T": 1.0}


@pytest.mark.parametrize("gamma, want", [(0.1, 1.49), (0.01, 1.35), (1.0, 3.02)])
def test_average_as_spread_matches_paper(gamma, want):
    taus = np.linspace(0, 1, 100_001)
    avg = quoting.as_spread(gamma, PAPER["sigma"], taus, PAPER["k"]).mean()
    assert avg == pytest.approx(want, abs=0.005)


def test_reservation_price_leans_against_inventory():
    assert quoting.reservation(100, 0, 0.1, 2, 0.5) == 100
    assert quoting.reservation(100, 3, 0.1, 2, 0.5) == pytest.approx(100 - 3 * 0.1 * 4 * 0.5)
    bid, ask = quoting.as_quotes(100, 3, 0.1, 2, 0.5, 1.5)
    assert ask - bid == pytest.approx(quoting.as_spread(0.1, 2, 0.5, 1.5))
    assert (bid + ask) / 2 < 100  # long: quotes shift down to sell


def test_glft_exact_shape():
    Q = 5
    db, da = quoting.glft_exact(Q, 0.1, 2.0, 140, 1.5, tau=1.0)
    q = np.arange(-Q, Q + 1)
    assert len(db) == len(q)
    assert np.isinf(db[-1]) and np.isinf(da[0])  # no bid at +Q, no ask at -Q
    assert np.all(np.diff(db[:-1]) > 0)  # the longer, the further the bid
    assert np.all(np.diff(da[1:]) < 0)  # the longer, the closer the ask
    assert np.allclose(db[:-1], da[1:][::-1])  # symmetry: delta_b(q) = delta_a(-q)


def test_glft_exact_approaches_closed_form_near_zero():
    Q = 20
    db, da = quoting.glft_exact(Q, 0.1, 2.0, 140, 1.5, tau=50.0)
    ab, aa = quoting.glft_approx(0, 0.1, 2.0, 140, 1.5)
    assert db[Q] == pytest.approx(ab, rel=0.10) and da[Q] == pytest.approx(aa, rel=0.10)


@pytest.mark.parametrize("Q, gamma, sigma, A, k",
                         [(30, 1.0, 2.0, 140, 1.5), (30, 0.1, 5.0, 10, 0.3)])
def test_glft_exact_stays_accurate_at_large_caps(Q, gamma, sigma, A, k):
    db, da = quoting.glft_exact(Q, gamma, sigma, A, k, tau=1.0)
    assert np.all(np.isfinite(db[:-1])) and np.all(np.isfinite(da[1:]))
    assert np.all(np.diff(db[:-1]) > 0) and np.all(np.diff(da[1:]) < 0)
    assert np.allclose(db[:-1], da[1:][::-1], rtol=1e-9)
