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
    df = pd.DataFrame({"symbol": [f"S{i}" for i in range(40)], "truth": rng.uniform(1, 20, 40),
                       "sigma_d": 0.02})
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


def test_nse_costs_uses_last_month_end_rank_and_stops_at_the_lake_end():
    d = pd.bdate_range("2025-10-01", "2025-12-31")
    bars = pd.concat([_bars(d, "AAA"), _bars(d, "BBB")])
    last_oct = d[d.month == 10][-1]
    uni = pd.DataFrame({"date": [d[0], last_oct, d[-1]], "symbol": ["BBB", "AAA", "BBB"],
                        "rank": [1, 1, 1]})
    out = c.nse_costs(bars, uni)
    # AAA ranked at the end of October: measured in November, only up to the lake end (Nov 26).
    # BBB ranked only on Oct 1 (not a month end) and Dec 31 (after the lake end): left out
    assert out["symbol"].tolist() == ["AAA"] and out["month"].tolist() == ["2025-11"]
    assert out["days"].tolist() == [len(d[(d.month == 11) & (d.day <= 26)])]
    assert set(out.columns) >= {"roll", "cs", "ar", "amihud", "impact_100000", "impact_1000000"}


def test_constant_baseline_is_the_bar_a_useless_estimator_meets():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"symbol": [f"S{i}" for i in range(60)], "truth": rng.uniform(1, 20, 60),
                       "sigma_d": rng.uniform(0.01, 0.05, 60)})
    for k in ("roll", "cs", "ar", "amihud"):
        df[k] = rng.uniform(1, 20, 60)  # unrelated to the truth
    s = c.score(df)
    gap = s["cs"]["calibrated_median_abs_log"] - s["constant"]["calibrated_median_abs_log"]
    assert abs(gap) < 0.2


def test_stock_months_with_an_action_day_are_left_out():
    d = pd.bdate_range("2025-09-01", "2025-10-31")
    bars = _bars(d, "AAA").assign(action=False)
    bars.loc[bars["date"] == d[d.month == 10][3], "action"] = True
    uni = pd.DataFrame({"date": [d[d.month == 9][-1]], "symbol": ["AAA"], "rank": [5]})
    out = c.nse_costs(bars, uni)
    assert out.empty and out.attrs["dropped"]["action"] == 1


def test_symbol_map_follows_rename_chains(tmp_path):
    (tmp_path / "_ref").mkdir()
    (tmp_path / "_ref" / "symbolchange.csv").write_text(
        "NAME OF THE COMPANY,OLD SYMBOL,NEW SYMBOL,EFFECTIVE DATE\n"
        " X LTD,AAA,BBB,01-JAN-2015\n X LTD,BBB,CCC,01-JAN-2020\n")
    assert c.symbol_map(tmp_path) == {"AAA": "CCC", "BBB": "CCC"}
