"""The market-making lab: one static page built from the committed derived data (docs/data)."""

import datetime
import json
import math
import re
from pathlib import Path
from string import Template

import numpy as np

from mm import plots

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
ICON = (
    "data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 16 16%22%3E"
    "%3Cpath d=%22M1 8h3l1-4 2 8 2-6 1 2h5%22 fill=%22none%22"
    " stroke=%22%232a78d6%22 stroke-width=%221.8%22 stroke-linejoin=%22round%22/%3E"
    "%3C/svg%3E"
)
HERE = Path(__file__).parent
CHARTS = (HERE / "charts.js").read_text(encoding="utf-8")
LABJS = (HERE / "lab.js").read_text(encoding="utf-8")
SIMUI = (HERE / "sim-ui.js").read_text(encoding="utf-8")
FILLSJS = (HERE / "fills.js").read_text(encoding="utf-8")
FILLS = Template((HERE / "fills.html").read_text(encoding="utf-8"))
BTJS = (HERE / "bt.js").read_text(encoding="utf-8")
COSTSJS = (HERE / "costs.js").read_text(encoding="utf-8")
COSTS = Template((HERE / "costs.html").read_text(encoding="utf-8"))
BT = Template((HERE / "backtest.html").read_text(encoding="utf-8"))
SIM = Template((HERE / "sim.html").read_text(encoding="utf-8"))
PAGE = Template((HERE / "page.html").read_text(encoding="utf-8"))
REPO = "https://github.com/Dhirajdas18/market-making-bot"


def micro_section(d: dict) -> str:
    if "micro" not in d:
        return '<p class="note">The first measurements are being built.</p>'
    m = d["micro"]
    rows = []
    for sym in m["symbols"]:
        x, c = m["stats"][sym], m["stats"][sym]["cost"]
        rows.append(
            f'<tr><th scope="row">{sym}</th><td>{x["spread_bp"]:.3f}</td>'
            f'<td>{x["spread_ticks"]:.2f}</td><td>{x["one_tick"]:.0%}</td>'
            f'<td>{x["at_touch"]:.0%}</td><td>{c["effective"]:.3f}</td>'
            f'<td>{c["impact_60s"]:.3f}</td><td>{c["realised_60s"]:+.3f}</td></tr>')
    days = m["days"]
    opts = "".join(f'<option value="{s}">{s}</option>' for s in m["symbols"])
    return f"""
<h3 id="spread">Spreads and what a maker keeps</h3>
<p class="note">How to read it: {len(days)} sample days ({days[0]} to {days[-1]}) of every best
bid/ask change and every trade on Binance USD-M perpetuals. Spread is the time-weighted gap between
the best ask and bid. Effective spread is what a taker paid over the mid, both ways. The mid move
is how far the mid went the taker’s way in the next 60 s: the maker’s adverse selection. What the
maker kept (realised) is the difference. All in basis points of the mid, weighted by order size.
{m["symbols"][2]} is the thinner symbol, picked by a rule fixed in advance (the widest spread in
basis points among the 30 most-traded others; volume rank {m["thin_rank"]}).</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Spreads and costs">
<table class="data"><thead><tr><th scope="col">Symbol</th><th scope="col">Spread (bp)</th>
<th scope="col">In ticks</th><th scope="col">Time at 1 tick</th>
<th scope="col">Orders at the touch</th><th scope="col">Effective (bp)</th>
<th scope="col">Mid move 60 s (bp)</th><th scope="col">Maker kept (bp)</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<p class="note">Below: only fills at the best price, the ones a maker quoting there gets. The
spread it earns against how far the mid moves against it in the next 60 seconds.</p>
<div id="c-decomp" class="sim-chart short" role="img"
     aria-label="Spread earned at the best price against the mid move after the fill"></div>
<h3 id="impact">Bigger orders move the price more</h3>
<p class="note">How to read it: the average mid move the taker’s way after a trade, 1 to 60
seconds later, for each fifth of orders by size. A maker filled by the biggest orders loses the
most.</p>
<div class="calc"><div class="calc-controls"><label>Symbol <select id="mi-sym">{opts}</select>
</label></div></div>
<div id="c-impact" class="sim-chart" role="img"
     aria-label="Mid move after a trade by order size and horizon"></div>
<h3 id="hourly">Spread through the day</h3>
<p class="note">How to read it: the quoted spread in each UTC hour against the symbol’s own
median, averaged over the sample days.</p>
<div id="c-hourly" class="sim-chart short" role="img"
     aria-label="Quoted spread by hour of day"></div>
<h3 id="roll">Can the spread be guessed from trade prices alone?</h3>
<p class="note">How to read it: Roll’s 1984 estimate uses only how trade prices bounce between bid
and ask. Each dot is a day; on the dashed line the guess equals the true effective spread. Days
where the formula gives no answer (prices trending) are left out.</p>
<div id="c-roll" class="sim-chart" role="img" aria-label="Roll estimate against true spread"></div>
""" + charts_js(m) + fills_section(d)


def fills_section(d: dict) -> str:
    if "fills" not in d or "micro" not in d:
        return ""
    f = d["fills"]
    errs = "; ".join(f"{s}: A {f['stats'][s]['A']:.3f}/s, k {f['stats'][s]['k']:.2f} per bp, "
                     f"held-out miss ×{np.exp(f['stats'][s]['heldout_err']):.2f} "
                     f"(in-sample ×{np.exp(f['stats'][s]['insample_err']):.2f})"
                     for s in f["symbols"])
    return FILLS.substitute(days=len(d["micro"]["days"]), usdt="100",
                            opts="".join(f"<option>{s}</option>" for s in f["symbols"]),
                            errs="Typical miss (median factor) — " + errs, data=json.dumps(f),
                            js=FILLSJS)


def charts_js(m: dict) -> str:
    """The charts (charts.js), drawn in the browser from the saved numbers."""
    data = {"symbols": m["symbols"], "stats": {
        s: {k: m["stats"][s][k] for k in ("cost", "touch", "by_size", "hourly_bp",
                                          "spread_bp", "roll_vs_true")} for s in m["symbols"]}}
    return ('<script id="mm-charts" type="application/json">' + json.dumps(data) + "</script>\n"
            "<script>\n" + CHARTS + "</script>")


def sim_section(d: dict) -> str:
    if "model" not in d:
        return '<p class="note">The simulator is being built.</p>'
    m = d["model"]
    g = m["glft_gap"]
    rows = "".join(
        f'<tr><th scope="row">γ {r["gamma"]:g}, {r["strategy"]}</th><td>{r["spread"]:.2f}</td>'
        f'<td>{r["profit"]:.1f}</td><td>{r["sd_profit"]:.1f}</td>'
        + (f'<td>{r["paper"][1]:.1f}</td><td>{r["paper"][2]:.1f}</td>' if r["paper"] else
           "<td>–</td><td>–</td>") + "</tr>" for r in m["rows"])
    opt = lambda v, sel: f'<option{" selected" if sel else ""}>{v}</option>'  # noqa: E731
    gam = "".join(opt(v, v == "0.1") for v in ("0.01", "0.1", "0.5", "1"))
    return SIM.substitute(gam=gam, rows=rows, n=f"{m['n']:,}", gap=f"{abs(g['rel']):.1%}",
                          data=json.dumps({"rows": m["rows"]}), labjs=LABJS, simui=SIMUI)


def backtest_section(d: dict) -> str:
    if "backtest" not in d:
        return '<p class="note">The backtest is being built.</p>'
    b = d["backtest"]
    gate = " ".join(
        f"{s}: {'passed' if b['stats'][s]['gate']['pass'] else 'failed'} "
        f"(DSR {b['stats'][s]['gate']['dsr']:.2f})." for s in b["symbols"])
    chk = d.get("check")
    checkhtml = ""
    if chk:
        rows = "".join(
            f'<tr><th scope="row">{s}</th><td>{r["mean"]:+.1f}</td><td>{r["p"]:.3f}</td>'
            f'<td>{("passed" if r["pass"] else "failed") if r["deciding"] else "beside"}</td></tr>'
            for s, r in chk["results"].items())
        checkhtml = (
            '<h3 id="bt-check">The once-only check, early 2024</h3>\n<p class="note">How to read '
            "it: each dot is one check day. The rule, written down and pushed before these days "
            "were read: mean profit above 0 with a block-bootstrap p below 0.05, for BTCUSDT and "
            "ETHUSDT separately.</p>\n"
            '<div class="table-scroll" tabindex="0" role="region" aria-label="Check results">'
            '<table class="data compact"><thead><tr><th scope="col">Symbol</th>'
            '<th scope="col">Mean USDT/day</th><th scope="col">p</th><th scope="col">Result</th>'
            f"</tr></thead><tbody>{rows}</tbody></table></div>\n"
            '<div id="c-bt-check" class="sim-chart" role="img" '
            'aria-label="Profit per check day by symbol"></div>')
    data = {"symbols": b["symbols"], "stats": {s: {k: b["stats"][s][k] for k in
                                                   ("variants", "chosen", "parts")}
                                               for s in b["symbols"]},
            "check": {"results": {s: {"daily": r["daily"]} for s, r in chk["results"].items()}}
            if chk else None}
    lv = d.get("live")
    livehtml = ""
    if lv and lv["rows"]:
        hrs = sum({r["session"]: r["hours"] for r in lv["rows"]}.values())
        livehtml = (
            '<h3 id="bt-live">Live, on paper</h3>\n<p class="note">How to read it: the same frozen '
            "versions run on Binance's live stream (paper only, no orders sent), "
            f"{hrs:.1f} hours in all, against their loss per hour on the 2023 days and, for the "
            "checked version, the 2024 check. Every session was replayed offline from its "
            "recording and gave the same result.</p>\n"
            '<div id="c-bt-live" class="sim-chart" role="img" '
            'aria-label="Profit per hour live against the backtest"></div>')
        data["live"] = lv["rows"]
    first = b["stats"][b["symbols"][0]]
    return BT.substitute(livehtml=livehtml, fitdays=len(first["days"]), checkdays=30, gate=gate,
                         opts="".join(f"<option>{s}</option>" for s in b["symbols"]),
                         checkhtml=checkhtml, data=json.dumps(data), js=BTJS)


def costs_section(d: dict) -> str:
    if "estimators" not in d or "nse" not in d:
        return '<p class="note">The cost estimates are being built.</p>'
    e, n = d["estimators"], d["nse"]
    miss = "; ".join(f"{name} ×{math.exp(e['score'][k]['median_abs_log']):.1f}"
                     for k, name in (("cs", "Corwin–Schultz"), ("ar", "Abdi–Ranaldo"),
                                     ("roll", "Roll")) if e["score"][k].get("median_abs_log"))
    data = {"months": [{k: r[k] for k in ("symbol", "month", "truth", "roll", "cs", "ar")}
                       for r in e["months"]], "yearly": n["yearly"], "flat": n["flat_bp"]}
    return COSTS.substitute(days=6, miss=miss + ".", y=f"{n['y']:.2f}", data=json.dumps(data),
                            js=COSTSJS)


SECTIONS = [
    ("Trading costs", "Spreads estimated from daily bars, scored against real Binance quotes, "
     "then applied to NSE stocks. Research only, not investment advice.", costs_section),
    ("Backtest", "The quoting model on real Binance ticks with fees, and its once-only check. "
     "Research only, not investment advice.", backtest_section),
    ("Quoting simulator", "Avellaneda–Stoikov, symmetric and GLFT quoting on a simulated "
     "market, run in your browser. Research only, not investment advice.", sim_section),
    ("What a quote faces", "Spreads, fills and adverse selection on Binance futures ticks. "
     "Research only, not investment advice.", micro_section),
]


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def build_html(d: dict) -> str:
    parts, nav = [], []
    for title, blurb, make in SECTIONS:
        sid = _slug(title)
        nav.append(f'<li><a href="#{sid}">{title}</a></li>')
        parts.append(f'<section id="{sid}">\n<h2>{title}</h2>\n<p>{blurb}</p>\n{make(d)}\n'
                     "</section>")
    dk, s = plots.DARK, plots.SERIES
    return PAGE.substitute(
        updated=datetime.date.today().strftime("%d %b %Y").lstrip("0"),
        icon=ICON, font=FONT, repo=REPO,
        surface=plots.SURFACE, text=plots.TEXT, text2=plots.TEXT_2, grid=plots.GRID,
        accent=s[0], accent2=s[1], green=s[2], violet=s[6], muted=plots.MUTED,
        d_surface=dk[plots.SURFACE], d_text=dk[plots.TEXT], d_text2=dk[plots.TEXT_2],
        d_grid=dk[plots.GRID], d_accent=dk[s[0]], d_accent2=dk[s[1]], d_green=dk[s[2]],
        d_violet=dk[s[6]], d_muted="#6b6a64",
        nav="\n".join(nav), sections="\n".join(parts),
    )
