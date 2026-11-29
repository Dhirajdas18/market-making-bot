import numpy as np
import pandas as pd

from mm import steps


def _q(rows):
    return pd.DataFrame(rows, columns=["ts", "update_id", "bid", "bid_qty", "ask", "ask_qty"])


def _t(rows):
    return pd.DataFrame(rows, columns=["ts", "price", "qty", "sign"])


def test_book_is_the_last_quote_at_or_before_t():
    q = _q([[0, 1, 10.0, 1, 10.2, 1], [1000, 2, 10.1, 2, 10.3, 3], [1001, 3, 9.0, 1, 9.2, 1]])
    s = steps.reduce_day(q, _t([]), latency_ms=0, start=0, end=4000)
    assert s["bid"].tolist()[:2] == [10.0, 10.1] and s["bid_qty"].tolist()[1] == 2
    assert s["bid"].tolist()[2] == 9.0  # quote at 1 001 is the book at t = 2 000


def test_trades_count_only_after_t_plus_latency():
    q = _q([[0, 1, 10.0, 1, 10.2, 1]])
    t = _t([[250, 9.8, 1, -1], [251, 9.9, 1, -1], [1250, 9.7, 1, -1], [600, 10.4, 1, 1]])
    s = steps.reduce_day(q, t, latency_ms=250, start=0, end=3000)
    # step 0 covers (250, 1 250]: the 250 ms trade is too early, 1 250 is in
    assert s["lo_sell"].tolist()[0] == 9.7 and s["hi_buy"].tolist()[0] == 10.4
    assert np.isinf(s["lo_sell"].tolist()[1]) and np.isinf(s["hi_buy"].tolist()[1])


def test_return_is_log_mid_change():
    q = _q([[0, 1, 9.9, 1, 10.1, 1], [1000, 2, 10.9, 1, 11.1, 1]])
    s = steps.reduce_day(q, _t([]), latency_ms=0, start=0, end=3000)
    assert s["ret"].iloc[0] == 0 and np.isclose(s["ret"].iloc[1], np.log(11 / 10))


def test_last_step_leaves_room_for_its_window():
    q = _q([[0, 1, 9.9, 1, 10.1, 1]])
    s = steps.reduce_day(q, _t([]), latency_ms=250, start=0, end=5000)
    assert s["t"].iloc[-1] + 1000 + 250 <= 5000
