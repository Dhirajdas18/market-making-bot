import numpy as np
import pandas as pd
import pytest

from mm import micro


def _q(rows):
    return pd.DataFrame(rows, columns=["ts", "update_id", "bid", "bid_qty", "ask", "ask_qty"])


def test_decomposition_identity():
    rng = np.random.default_rng(1)
    m = 100 + rng.normal(size=1000)
    mh = m + rng.normal(size=1000)
    p = m + rng.normal(scale=0.05, size=1000)
    s = rng.choice([-1, 1], size=1000)
    eff = micro.effective_bp(p, m, s)
    assert np.allclose(eff, micro.realised_bp(p, m, mh, s) + micro.impact_bp(m, mh, s))


def test_buy_above_mid_has_positive_effective_spread():
    eff = micro.effective_bp(np.array([10.05]), np.array([10.0]), np.array([1]))
    assert eff[0] == pytest.approx(100)


def test_quote_at_same_ms_as_trade_is_not_prevailing():
    q = micro.quoted(micro.clean(_q([[1000, 1, 9.9, 1, 10.1, 1], [1500, 2, 19.9, 1, 20.1, 1]]))[0])
    t = pd.DataFrame({"ts": [1500], "price": [10.1], "qty": [1.0], "sign": [1]})
    assert micro.match(t, q)["mid"].tolist() == [10.0]


def test_crossed_and_locked_quotes_dropped_and_counted():
    q, n = micro.clean(_q([[1, 1, 10, 1, 11, 1], [2, 2, 11, 1, 11, 1], [3, 3, 12, 1, 11, 1],
                           [4, 4, 10, 1, 11, 1]]))
    assert n == 2 and q["ts"].tolist() == [1, 4]


def test_time_weighting_by_duration():
    ts = np.concatenate([[0], 59_000 + np.arange(100)])
    x = np.concatenate([[1.0], np.full(100, 100.0)])
    tw = micro.time_weighted(x, ts, end=59_100)
    assert tw == pytest.approx((59_000 * 1 + 100 * 100) / 59_100)
    assert tw < 2  # the 59 s quote dominates 100 one-ms quotes


def test_taker_orders_merge_same_ms_same_side():
    t = pd.DataFrame({"ts": [5, 5, 5, 9], "price": [10.0, 10.1, 9.0, 10.0],
                      "qty": [1.0, 3.0, 2.0, 1.0], "sign": [1, 1, -1, 1]})
    o = micro.taker_orders(t)
    assert len(o) == 3
    buy = o[(o.ts == 5) & (o.sign == 1)].iloc[0]
    assert buy.qty == 4 and buy.price == pytest.approx(10.075) and buy.worst == 10.1


def test_mid_after_takes_last_mid_at_or_before_horizon():
    q = micro.quoted(micro.clean(_q([[0, 1, 9, 1, 11, 1], [1000, 2, 19, 1, 21, 1],
                                     [3000, 3, 29, 1, 31, 1]]))[0])
    assert micro.mid_after(q, np.array([0, 0]), 1000).tolist() == [20.0, 20.0]
    assert micro.mid_after(q, np.array([500]), 1000).tolist() == [20.0]
    assert micro.mid_after(q, np.array([2500]), 1000).tolist() == [30.0]


def test_roll_recovers_bounce_spread():
    rng = np.random.default_rng(7)
    p = 100 + 0.1 * rng.choice([-0.5, 0.5], size=200_000)  # constant mid, spread 0.1
    assert micro.roll_bp(p) == pytest.approx(10, rel=0.02)  # 0.1 / 100 = 10 bp


def test_roll_nan_when_covariance_positive():
    assert np.isnan(micro.roll_bp(np.cumsum(np.ones(100))))


def test_day_on_tiny_case():
    q = _q([[0, 1, 9.9, 1, 10.1, 1], [10_000, 2, 9.8, 1, 10.2, 1], [100_000, 3, 9.9, 1, 10.1, 1]])
    t = pd.DataFrame({"ts": [5_000, 5_000, 6_000], "price": [10.1, 10.2, 9.9],
                      "qty": [1.0, 1.0, 2.0], "sign": [1, 1, -1]})
    d = micro.day(q, t, tick=0.1, end=200_000)
    o = d["orders"]
    assert len(o) == 2 and d["crossed"] == 0
    assert o["at_touch"].tolist() == [False, True]  # buy walked to 10.2; sell at the bid
    assert o["imp10"].tolist() == pytest.approx([0.0, 0.0])  # mid unchanged at 15 s / 16 s
    assert d["spread_ticks"] == pytest.approx((2 * 10_000 + 4 * 90_000 + 2 * 100_000) / 200_000)


def test_orders_in_a_ms_where_both_sides_traded_are_flagged():
    q = _q([[0, 1, 9.9, 1, 10.1, 1], [5_000, 2, 9.7, 1, 9.9, 1], [100_000, 3, 9.9, 1, 10.1, 1]])
    t = pd.DataFrame({"ts": [5_000, 7_000, 7_000, 9_000], "price": [9.9, 9.9, 9.7, 9.9],
                      "qty": [1.0, 1.0, 1.0, 1.0], "sign": [1, 1, -1, 1]})
    o = micro.day(q, t, tick=0.1, end=200_000)["orders"]
    # only 7 000 (both sides traded in one ms) is flagged; a quote change in the order's own ms is
    # normal (the trade itself changes the book), and flagging on price would select on the outcome
    assert o["ambiguous"].tolist() == [False, True, True, False]
