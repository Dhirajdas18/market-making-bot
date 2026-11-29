import numpy as np
import pandas as pd

from mm import fills


def _q(rows):
    return pd.DataFrame(rows, columns=["ts", "update_id", "bid", "bid_qty", "ask", "ask_qty"])


def _t(rows):
    return pd.DataFrame(rows, columns=["ts", "price", "qty", "sign"])


def _one(q, t, side="bid", size=1.0, t0=1000):
    o = fills.orders_at_touch(q, np.array([t0]), side, size)
    return fills.simulate_fills(o, q, t, side, size, horizon_ms=60_000).iloc[0]


def test_trade_in_the_placement_ms_does_not_count():
    q = _q([[0, 1, 10.0, 5, 10.1, 5]])
    r = _one(q, _t([[1000, 9.9, 1, -1]]))
    assert np.isnan(r["t_through"]) and np.isnan(r["t_touch"])
    r = _one(q, _t([[1000, 9.9, 1, -1], [1001, 9.9, 1, -1]]))
    assert r["t_through"] == 1001 and r["t_touch"] == 1001


def test_fifo_needs_the_queue_ahead_traded_first():
    q = _q([[0, 1, 10.0, 5, 10.1, 5]])
    t = _t([[2000, 10.0, 3, -1], [3000, 10.0, 3, -1], [4000, 10.0, 3, -1]])
    r = _one(q, t)
    assert r["t_touch"] == 2000  # upper bound: any 1 unit at our price
    assert r["t_fifo"] == 3000  # 5 ahead + our 1 = 6 traded by 3 000
    assert np.isnan(r["t_through"])


def test_capped_uses_cancels_seen_in_the_book():
    # 5 ahead, then the level shows only 1 left with nothing traded: 4 cancelled ahead of us
    q = _q([[0, 1, 10.0, 5, 10.1, 5], [1500, 2, 10.0, 1, 10.1, 5]])
    t = _t([[2000, 10.0, 2, -1]])
    r = _one(q, t)
    assert r["t_capped"] == 2000 and np.isnan(r["t_fifo"])


def test_order_keeps_its_price_when_the_touch_moves_away():
    q = _q([[0, 1, 10.0, 5, 10.1, 5], [1500, 2, 10.05, 2, 10.1, 5]])
    t = _t([[3000, 10.05, 2, -1], [4000, 10.0, 7, -1]])
    r = _one(q, t)
    assert r["price"] == 10.0 and r["t_touch"] == 4000 and r["t_fifo"] == 4000


def test_ask_side_mirrors_bid_side():
    q = _q([[0, 1, 10.0, 5, 10.1, 4]])
    r = _one(q, _t([[2000, 10.1, 5, 1], [2500, 10.2, 1, 1]]), side="ask")
    assert r["price"] == 10.1 and r["t_fifo"] == 2000 and r["t_through"] == 2500


def test_rule_ordering_on_random_books():
    rng = np.random.default_rng(5)
    for _ in range(30):
        n = 200
        ts = np.sort(rng.integers(0, 120_000, n))
        bid = 100 + 0.1 * np.cumsum(rng.choice([-1, 0, 0, 1], n))
        q = _q(np.c_[ts, np.arange(n), bid, rng.integers(1, 20, n), bid + 0.1,
                     rng.integers(1, 20, n)].tolist())
        m = 400
        tt = np.sort(rng.integers(0, 120_000, m))
        near = np.interp(tt, ts, bid)
        t = _t(np.c_[tt, np.round(near + 0.1 * rng.integers(-2, 3, m), 1), rng.integers(1, 6, m),
                     rng.choice([-1, 1], m)].tolist())
        o = fills.orders_at_touch(q, np.array([5_000, 30_000]), "bid", 1.0)
        r = fills.simulate_fills(o, q, t, "bid", 1.0, horizon_ms=60_000)
        tt_, tc, tf, th = (r[c].fillna(np.inf).to_numpy()
                           for c in ("t_touch", "t_capped", "t_fifo", "t_through"))
        assert np.all(tt_ <= tc) and np.all(tc <= tf) and np.all(tf <= th)
