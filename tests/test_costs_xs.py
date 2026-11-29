import numpy as np
import pandas as pd
import pytest

from mm import costs_xs as c


def test_halves_are_disjoint_and_cover_all_symbols():
    syms = [f"S{i}" for i in range(61)] * 2
    a, b = c.split_halves(syms)
    assert not a & b and a | b == set(syms) and abs(len(a) - len(b)) <= 1


def test_score_perfect_estimator_and_calibration_uses_other_half():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"symbol": [f"S{i}" for i in range(40)], "truth": rng.uniform(1, 20, 40)})
    df["roll"] = df["truth"] * 2.0  # biased but perfectly ranked: calibration removes the bias
    df["cs"] = df["truth"]
    df["ar"] = rng.uniform(1, 20, 40)
    df["amihud"] = df["truth"]
    s = c.score(df)
    assert s["cs"]["spearman"] == pytest.approx(1) and s["cs"]["median_abs_log"] == pytest.approx(0)
    assert s["roll"]["median_ratio"] == pytest.approx(2)
    assert s["roll"]["calibrated_median_abs_log"] == pytest.approx(0, abs=1e-9)
    assert s["ar"]["calibrated_median_abs_log"] > 0.2


def _bars(dates, sym, px=100.0):
    n = len(dates)
    return pd.DataFrame({"date": dates, "symbol": sym, "high": px * 1.01, "low": px * 0.99,
                         "close": px * (1 + 0.001 * np.resize([1, -1], n)), "value": 1e9})


def test_nse_costs_uses_month_end_membership_and_stops_at_the_lake_end():
    d = pd.bdate_range("2025-10-01", "2025-12-31")
    bars = pd.concat([_bars(d, "AAA"), _bars(d, "BBB")])
    last_oct = d[d.month == 10][-1]
    uni = pd.DataFrame({"date": [d[0], last_oct, d[-1]], "symbol": ["BBB", "AAA", "BBB"],
                        "rank": [1, 1, 1]})
    out = c.nse_costs(bars, uni)
    # BBB ranked only on Oct 1 (not month end) and Dec 31 (after the lake end): left out
    assert out["symbol"].tolist() == ["AAA"] and out["month"].tolist() == ["2025-10"]
    assert set(out.columns) >= {"roll", "cs", "ar", "amihud", "impact_100000", "impact_1000000"}
