import numpy as np
import pytest

from mm import estimators as e


def _days(spread, n_days=250, vol=0.002, steps=400, seed=0, gap=0.0):
    """Trades at the efficient price ± half spread (random side), the efficient price a random walk
    with daily vol `vol`; optional overnight jumps of size `gap` every day. Daily high, low, close
    from trade prices, as an exchange's daily bar is built."""
    rng = np.random.default_rng(seed)
    m, hi, lo, cl = 100.0, [], [], []
    for _ in range(n_days):
        m *= np.exp(gap * rng.choice([-1, 1]))
        path = m * np.exp(np.cumsum(rng.normal(0, vol / np.sqrt(steps), steps)))
        px = path * (1 + spread / 2 * rng.choice([-1, 1], steps))
        hi.append(px.max()), lo.append(px.min()), cl.append(px[-1])
        m = path[-1]
    return np.array(hi), np.array(lo), np.array(cl)


@pytest.mark.parametrize("s", [0.002, 0.005])
def test_estimators_recover_a_known_spread_when_volatility_is_small(s):
    h, lo, c = _days(s)
    assert e.roll(c) == pytest.approx(s, rel=0.35)
    assert np.mean(e.corwin_schultz(h, lo, c)) == pytest.approx(s, rel=0.35)
    assert e.abdi_ranaldo(h, lo, c) == pytest.approx(s, rel=0.35)


def test_corwin_schultz_overnight_gap_adjustment_helps_but_does_not_fully_fix_gaps():
    """2% overnight jumps (10x the daily vol): unadjusted, the two-day range swamps the formula and
    the estimate floors at 0; the paper's shift recovers part of the true 0.003."""
    h, lo, c = _days(0.003, gap=0.02, seed=1)
    adj = np.mean(e.corwin_schultz(h, lo, c))
    raw = np.mean(e.corwin_schultz(h, lo, c, gap_adjust=False))
    assert raw < 0.0002 and 0.001 < adj < 0.003


def test_zero_spread_gives_near_zero_and_negatives_are_floored():
    h, lo, c = _days(0.0, vol=0.01)
    assert np.all(e.corwin_schultz(h, lo, c) >= 0)
    assert e.roll(c) < 0.002 and e.abdi_ranaldo(h, lo, c) < 0.002


def test_amihud_and_sqrt_impact():
    assert e.amihud([100, 101, 100], [1e6, 2e6, 4e6]) == pytest.approx(
        np.mean([np.log(1.01) / 2e6, np.log(1.01) / 4e6]), rel=1e-6)
    assert e.sqrt_impact(0.02, 1e5, 1e9, 1.0) == pytest.approx(0.02 * 0.01)
