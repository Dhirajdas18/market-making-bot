import numpy as np
import pandas as pd

from mm import symbols


def test_infer_tick_from_price_changes():
    p = np.array([100.0, 100.3, 100.1, 100.1, 99.9, 100.4])
    assert symbols.infer_tick(p) == 0.1
    assert symbols.infer_tick(np.array([0.01234, 0.01236, 0.01235])) == 0.00001


def test_pick_wide_takes_widest_bp_spread_in_top_n_skipping_majors():
    ranked = ["BTCUSDT", "ETHUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]
    spreads = {"AAAUSDT": 1.0, "BBBUSDT": 3.0, "CCCUSDT": float("nan"), "DDDUSDT": 9.0}
    seen = []

    def med_bp(sym):
        seen.append(sym)
        return spreads[sym]

    sym, tried = symbols.pick_wide(ranked, med_bp, top=3)
    assert sym == "BBBUSDT"  # DDD is outside the top 3; CCC has no data
    assert seen == ["AAAUSDT", "BBBUSDT", "CCCUSDT"] and len(tried) == 3


def test_top_by_volume_sums_fit_zone_only():
    bars = {"X": pd.DataFrame({"day": ["2023-05-15", "2023-05-16"], "quote_volume": [1e9, 1.0]}),
            "Y": pd.DataFrame({"day": ["2023-05-16", "2023-05-17"], "quote_volume": [2.0, 2.0]})}
    assert symbols.rank_by_volume(bars) == ["Y", "X"]


def test_infer_tick_is_gcd_not_smallest_step():
    # quotes that never sit on adjacent levels: steps 0.0002, 0.0003, 0.0005 -> tick 0.0001
    assert symbols.infer_tick(np.array([7.0, 7.0002, 7.0005, 7.001])) == 0.0001


def test_infer_tick_ignores_rare_off_grid_quotes():
    p = np.concatenate([np.round(30000 + 0.1 * np.arange(10_000), 1), [30000.23]])
    assert symbols.infer_tick(p) == 0.1
    assert symbols.infer_tick(np.concatenate([np.round(1 + 0.0001 * np.arange(500), 4)])) == 0.0001
