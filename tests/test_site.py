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
