import numpy as np
import pandas as pd
import pytest

from mm import engine

BASE = {"gamma": 0.1, "fair": "mid", "pull": False, "pull_level": np.inf, "A": 0.07, "k": 0.74,
        "Q": 3, "size_usdt": 100.0, "tick": 0.1, "maker": 0.0002, "taker": 0.0005,
        "optimistic": False, "warmup": 5}


def _steps(n, bid=100.0, lo=np.inf, hi=-np.inf):
    t = np.arange(n, dtype=np.int64) * 1000
    return pd.DataFrame({"t": t, "bid": bid, "bid_qty": 1.0, "ask": bid + 0.1, "ask_qty": 1.0,
                         "ret": np.r_[0, np.random.default_rng(0).normal(0, 1e-5, n - 1)],
                         "lo_sell": lo, "hi_buy": hi})


def test_inventory_never_passes_the_cap():
    s = _steps(50, lo=0.0)  # every bid would fill
    r = engine.run_day(s, BASE, funding=[], record=True)
    assert max(r["q_path"]) == 3 and r["fills"] == 3


def test_no_quotes_during_warmup_and_no_lookahead():
    s = _steps(60, lo=0.0)
    a = engine.run_day(s, BASE, funding=[], record=True)
    s2 = s.copy()
    s2.loc[30:, ["bid", "ask"]] += 50  # change the future only
    b = engine.run_day(s2, BASE, funding=[], record=True)
    assert a["q_path"][:5] == [0] * 5
    assert a["q_path"][:30] == b["q_path"][:30] and a["cash_path"][:30] == b["cash_path"][:30]


def test_fee_and_flatten_costs():
    s = _steps(20)
    s.loc[10, "lo_sell"] = 0.0  # one buy fill at step 10
    r = engine.run_day(s, BASE, funding=[], record=True)
    assert r["fills"] == 1
    units = 100.0 / 100.05
    bid = r["fill_prices"][0]
    want = -bid * units * (1 + 0.0002) + 100.0 * units * (1 - 0.0005)  # flatten: sell at the bid
    assert r["pnl"] == pytest.approx(want)
    assert r["fees"] == pytest.approx(bid * units * 0.0002 + 100.0 * units * 0.0005)


def test_long_position_pays_positive_funding():
    s = _steps(20)
    s.loc[8, "lo_sell"] = 0.0
    no = engine.run_day(s, BASE, funding=[], record=True)
    yes = engine.run_day(s, BASE, funding=[(15_000, 0.001)], record=True)
    units = 100.0 / 100.05
    assert yes["pnl"] - no["pnl"] == pytest.approx(-units * 100.05 * 0.001)
    assert yes["funding"] == pytest.approx(units * 100.05 * 0.001)


def test_pessimistic_needs_a_trade_through_optimistic_a_touch():
    s = _steps(20)
    r0 = engine.run_day(s, BASE, funding=[], record=True)
    bid = r0["bid_path"][10]
    s.loc[10, "lo_sell"] = bid
    assert engine.run_day(s, BASE, funding=[])["fills"] == 0
    assert engine.run_day(s, dict(BASE, optimistic=True), funding=[])["fills"] == 1


def test_draw_days_extends_the_sample_and_stays_in_zone():
    from mm import backtest, binance
    fit = backtest.fit_days()
    assert len(fit) == 48 and set(binance.sample_days()) <= set(fit)
    assert all(binance.FIT[0] <= d <= binance.FIT[1] for d in fit)
    chk = backtest.check_days()
    assert len(chk) == 30 and all(binance.CHECK[0] <= d <= binance.CHECK[1] for d in chk)
    assert fit == backtest.fit_days() and chk == backtest.check_days()  # seeded


def test_fill_test_compares_whole_ticks():
    # 3 * 0.1 is 0.30000000000000004 in floats; a sell exactly at 0.3 is not *through* the bid
    assert not engine.crosses(0.3, 3 * 0.1, 0.1, "bid", optimistic=False)
    assert engine.crosses(0.2, 3 * 0.1, 0.1, "bid", optimistic=False)
    assert engine.crosses(0.3, 3 * 0.1, 0.1, "bid", optimistic=True)
    assert engine.crosses(0.3, 3 * 0.1, 0.1, "ask", optimistic=True)  # buy at our ask reaches it
    assert not engine.crosses(np.inf, 3 * 0.1, 0.1, "bid", optimistic=True)


def test_short_side_and_flatten_buy_at_ask():
    s = _steps(20)
    s.loc[10, "hi_buy"] = 1e9  # one sell fill at our ask
    r = engine.run_day(s, BASE, funding=[(15_000, 0.001)], record=True)
    units = 100.0 / 100.05
    ask = r["fill_prices"][0]
    want = ask * units * (1 - 0.0002) + units * 100.05 * 0.001 - 100.1 * units * (1 + 0.0005)
    assert r["end_q"] == -1 and r["pnl"] == pytest.approx(want)  # short receives positive funding


def test_quotes_sit_on_the_grid_and_never_cross():
    s = _steps(20)
    r = engine.run_day(s, dict(BASE, gamma=50.0), funding=[], record=True)  # still post-only
    b = [x for x in r["bid_path"] if x == x]
    assert b and all(abs(x / 0.1 - round(x / 0.1)) < 1e-6 for x in b)
    assert all(x <= 100.1 - 0.1 + 1e-9 for x in b)


def test_pull_stops_quoting_in_fast_markets():
    s = _steps(80)
    s.loc[40:, "ret"] = 0.01  # 100 bp a second
    r = engine.run_day(s, dict(BASE, pull=True, pull_level=50.0), funding=[], record=True)
    assert all(x == x for x in r["bid_path"][10:39]) and all(x != x for x in r["bid_path"][45:])
