from mm.site import build_html


def test_page_builds_without_data():
    html = build_html({})
    assert "<title>Market Making Lab</title>" in html and "$" not in html.split("<style>")[0]


def _fake():
    size = [{"quintile": i, "median_notional": 10.0 * i, "orders": 5, "effective": 0.1,
             "at_touch": 0.9, "impact_1s": 0.1, "impact_10s": 0.2, "impact_60s": 0.3}
            for i in range(1, 6)]
    st = {"spread_bp": 0.04, "spread_ticks": 1.01, "one_tick": 0.99, "at_touch": 0.9,
          "cost": {"effective": 0.09, "impact_1s": 0.3, "impact_10s": 0.5, "impact_60s": 0.8,
                   "realised_60s": -0.7},
          "touch": {"effective": 0.02, "impact_60s": 1.4, "notional_share": 0.5,
                    "realised_60s": -1.38},
          "by_size": size, "hourly_bp": [0.04] * 24,
          "roll_vs_true": [{"roll": None, "quoted": 0.04, "effective": 0.09}]}
    syms = ["BTCUSDT", "ETHUSDT", "XUSDT"]
    return {"symbols": syms, "days": ["2023-05-19", "2023-12-30"], "thin_rank": 9,
            "stats": dict.fromkeys(syms, st)}


def test_micro_section_has_every_chart_and_valid_json():
    import json
    import re

    html = build_html({"micro": _fake()})
    for cid in ("c-decomp", "c-impact", "c-hourly", "c-roll"):
        assert f'id="{cid}"' in html
    pat = r'<script id="mm-charts" type="application/json">(.*?)</script>'
    blob = re.search(pat, html).group(1)
    assert json.loads(blob)["symbols"][2] == "XUSDT"
    assert "XUSDT is the thinner symbol" in html.replace("\n", " ")


def test_sim_section_embeds_model_and_scripts():
    rows = [{"gamma": 0.1, "strategy": s, "spread": 1.49, "profit": 65.0, "sd_profit": 6.6,
             "final_q": 0.0, "sd_q": 2.9, "fills": 97.0,
             "paper": [1.49, 65.0, 6.6, 0.08, 2.9] if s != "glft" else None}
            for s in ("inventory", "symmetric", "glft")]
    html = build_html({"model": {"n": 10_000, "rows": rows, "glft_gap": {"rel": 0.001}}})
    for cid in ("c-sim-path", "c-sim-hist", "c-paper", "sim-run", "mm-model"):
        assert f'id="{cid}"' in html
    assert "const MM =" in html and "10,000 simulated days" in html.replace("\n", " ")


def test_fills_section_renders_with_micro():
    rules = {r: {"fill_rate": 0.5, "median_wait_s": 3.0, "markout_1s": 0.1, "markout_10s": 0.0,
                 "markout_60s": -0.5} for r in ("through", "fifo", "capped", "touch")}
    st = {"orders": 10, "rules": rules, "A": 0.1, "k": 0.5, "deltas": [0.25, 0.5],
          "obs": [0.1, 0.05], "fit": [0.1, 0.05], "blocks": [], "heldout_err": 0.1,
          "insample_err": 0.05}
    syms = ["BTCUSDT", "ETHUSDT", "XUSDT"]
    f = {"symbols": syms, "rules": list(rules), "stats": dict.fromkeys(syms, st)}
    html = build_html({"micro": _fake(), "fills": f})
    assert 'id="c-fillrules"' in html and 'id="c-intensity"' in html and "$" not in html.split(
        '<script id="mm-fills"')[0].split("<main")[1]


def test_backtest_section_with_and_without_check():
    st = {"gate": {"pass": False, "dsr": 0.0}, "chosen": "g1-mid-all", "days": ["d"] * 48,
          "variants": {"g1-mid-all": {"mean": -1.0, "sd": 1.0, "sharpe": -1.0}},
          "parts": {"spread": 1.0, "inventory": -1.0, "fees": 1.0, "funding": 0.0}}
    b = {"symbols": ["BTCUSDT"], "stats": {"BTCUSDT": st}}
    html = build_html({"backtest": b})
    assert 'id="c-bt-variants"' in html and 'id="c-bt-check"' not in html
    chk = {"results": {"BTCUSDT": {"mean": -2.0, "p": 0.9, "pass": False, "deciding": True,
                                   "daily": [-1.0, -3.0]}}}
    html = build_html({"backtest": b, "check": chk})
    assert 'id="c-bt-check"' in html and "failed" in html


def test_backtest_section_shows_live_rows():
    st = {"gate": {"pass": False, "dsr": 0.0}, "chosen": "g1-mid-all", "days": ["d"] * 48,
          "variants": {"g1-mid-all": {"mean": -1.0, "sd": 1.0, "sharpe": -1.0}},
          "parts": {"spread": 1.0, "inventory": -1.0, "fees": 1.0, "funding": 0.0}}
    rows = [{"session": "s1", "symbol": "BTCUSDT", "variant": "g1-mid-all", "hours": 1.0,
             "pnl": -1.0, "fills": 3, "pnl_per_hour": -1.0, "fit_per_hour": -0.5,
             "check_per_hour": None, "reason": "end"}]
    html = build_html({"backtest": {"symbols": ["BTCUSDT"], "stats": {"BTCUSDT": st}},
                       "live": {"rows": rows}})
    assert 'id="c-bt-live"' in html and "1.0 hours in all" in html


def test_costs_section_has_both_charts_and_valid_json():
    import json
    import re

    from mm.site import costs_section
    months = [{"symbol": "AUSDT", "month": "2023-10", "truth": 1.0, "roll": 0.0, "cs": 2.0,
               "ar": 1.5}]
    sc = {k: {"spearman": 0.5, "median_abs_log": 0.7} for k in ("roll", "cs", "ar")}
    nse = {"y": 2.4, "yearly": [{"year": "2024", "imp1": 5.0, "imp10": 15.0, "cs_cal": 3.0}],
           "flat_bp": 5.0}
    html = costs_section({"estimators": {"months": months, "score": sc}, "nse": nse})
    assert 'id="c-est"' in html and 'id="c-nse"' in html and "$" not in html.split("<script>")[0]
    json.loads(re.search(r'id="mm-costs" type="application/json">(.*?)</script>', html).group(1))
