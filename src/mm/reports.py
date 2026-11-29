"""`mm report <topic>`: each topic builds its charts into out/ and returns the numbers it prints."""

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mm import (
    backtest,
    binance,
    costs_xs,
    engine,
    fills,
    gate,
    micro,
    plots,
    quoting,
    sim,
    steps,
    symbols,
)

DOCS = Path("docs/data")


def derived() -> Path:
    return binance.data_dir().parent / "derived"


def _end(day: dt.date) -> int:
    start = dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC)
    return int(start.timestamp() * 1000) + 86_400_000


def _months() -> list[str]:
    lo, hi = binance.FIT
    return [f"{lo.year}-{m:02d}" for m in range(lo.month, hi.month + 1)]


def volume_ranking() -> list[str]:
    """USD-M perpetuals (Binance's bookTicker listing) by fit-zone quote volume; cached."""
    path = derived() / "volume_rank.json"
    if path.exists():
        return json.loads(path.read_text())

    def bars(sym):
        parts = []
        for m in _months():
            try:
                parts.append(binance.daily_bars(sym, m))
            except FileNotFoundError:  # not listed that month
                pass
        return sym, (pd.concat(parts) if parts else None)

    syms = [s for s in symbols.listed() if "_" not in s]
    with ThreadPoolExecutor(8) as ex:
        got = {s: b for s, b in ex.map(bars, syms) if b is not None}
    ranked = symbols.rank_by_volume(got)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ranked))
    return ranked


def _spread(sym: str, day: dt.date) -> tuple[float, float]:
    """Time-weighted quoted spread that day, in bp and in ticks."""
    q, _ = micro.clean(binance.quotes(sym, day))
    tick = symbols.infer_tick(np.concatenate([q["bid"].to_numpy(), q["ask"].to_numpy()]))
    qt = micro.quoted(q, tick)
    ts = qt["ts"].to_numpy()
    return (micro.time_weighted(qt["spread_bp"].to_numpy(), ts, _end(day)),
            micro.time_weighted(qt["spread_ticks"].to_numpy(), ts, _end(day)))


def thin_symbol() -> tuple[str, int, list[dict]]:
    """The rule's pick (symbols.pick_wide), its volume rank, and every candidate; cached."""
    path = derived() / "thin_pick.json"
    if path.exists():
        r = json.loads(path.read_text())
        return r["symbol"], r["rank"], r["tried"]
    ranked = volume_ranking()
    days = binance.sample_days()[:4]
    ticks = {}

    def med(sym):
        try:
            got = [_spread(sym, d) for d in days]
        except FileNotFoundError:  # no bookTicker file that day
            return float("nan")
        ticks[sym] = float(np.median([g[1] for g in got]))
        return float(np.median([g[0] for g in got]))

    sym, tried = symbols.pick_wide(ranked, med)
    for t in tried:
        t["median_ticks"] = ticks.get(t["symbol"], float("nan"))
    rank = ranked.index(sym) + 1
    path.write_text(json.dumps(_nulls({"symbol": sym, "rank": rank, "tried": tried})))
    return sym, rank, tried


def day_stats(sym: str, day: dt.date) -> tuple[dict, pd.DataFrame]:
    """micro.day for one symbol-day, cached as json + parquet under data/derived/micro."""
    base = derived() / "micro" / sym / day.isoformat()
    if base.with_suffix(".json").exists():
        return (json.loads(base.with_suffix(".json").read_text()),
                pd.read_parquet(base.with_suffix(".parquet")))
    q = binance.quotes(sym, day)
    tick = symbols.infer_tick(np.concatenate([q["bid"].to_numpy(), q["ask"].to_numpy()]))
    r = micro.day(q, binance.trades(sym, day), tick, _end(day))
    px = np.rint(np.concatenate([q["bid"].to_numpy(), q["ask"].to_numpy()]) * 1e8).astype(np.int64)
    r_off = int(np.sum(px % int(round(tick * 1e8)) != 0))
    orders = r.pop("orders")
    r["tick"] = tick
    r["off_grid"] = r_off
    base.parent.mkdir(parents=True, exist_ok=True)
    orders.to_parquet(base.with_suffix(".parquet"), index=False)
    base.with_suffix(".json").write_text(json.dumps(r))
    return r, orders


def _nulls(x):
    """NaN -> null, so the page's JSON stays valid."""
    if isinstance(x, dict):
        return {k: _nulls(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_nulls(v) for v in x]
    if isinstance(x, float) and x != x:
        return None
    return x


def _wmean(x, w) -> float:
    return float(np.sum(x * w) / np.sum(w))


def summarise(days: list[dict], orders: pd.DataFrame) -> dict:
    """One symbol over the sample days: spread facts and notional-weighted costs by size."""
    w = orders["notional"].to_numpy()
    cost = {"effective": _wmean(orders["eff"], w)}
    for h in micro.HORIZONS_MS:
        k = f"imp{h // 1000}"
        cost[f"impact_{h // 1000}s"] = _wmean(orders[k], w)
        cost[f"realised_{h // 1000}s"] = cost["effective"] - cost[f"impact_{h // 1000}s"]
    t = orders[orders["at_touch"]]
    tw_ = t["notional"].to_numpy()
    c = t[~t["ambiguous"]]
    touch = {"effective": _wmean(t["eff"], tw_), "impact_60s": _wmean(t["imp60"], tw_),
             "notional_share": float(tw_.sum() / w.sum()),
             "ambiguous_share": float(orders["ambiguous"].mean()),
             "clean_effective": _wmean(c["eff"], c["notional"]),
             "clean_impact_60s": _wmean(c["imp60"], c["notional"])}
    touch["realised_60s"] = touch["effective"] - touch["impact_60s"]
    q = pd.qcut(orders["notional"], 5, labels=False, duplicates="drop")
    by_size = []
    for i in sorted(q.unique()):
        g = orders[q == i]
        gw = g["notional"].to_numpy()
        row = {"quintile": int(i) + 1, "median_notional": float(g["notional"].median()),
               "orders": len(g), "effective": _wmean(g["eff"], gw),
               "at_touch": float(g["at_touch"].mean())}
        for h in micro.HORIZONS_MS:
            row[f"impact_{h // 1000}s"] = _wmean(g[f"imp{h // 1000}"], gw)
        by_size.append(row)
    med = lambda k: float(np.nanmedian([d[k] for d in days]))  # noqa: E731
    return {
        "ticks": sorted({d["tick"] for d in days}), "days": len(days),
        "quotes": int(sum(d["quotes"] for d in days)),
        "trades": int(sum(d["trades"] for d in days)), "orders": len(orders),
        "crossed": int(sum(d["crossed"] for d in days)),
        "off_grid": int(sum(d["off_grid"] for d in days)),
        "spread_bp": med("spread_bp"), "spread_ticks": med("spread_ticks"),
        "one_tick": float(np.mean([d["one_tick"] for d in days])),
        "at_touch": float(orders["at_touch"].mean()),
        "roll_bp": med("roll_bp"), "roll_nan_days": int(sum(np.isnan(d["roll_bp"]) for d in days)),
        "daily_effective_bp": float(np.median([d["eff_bp"] for d in days])),
        "cost": cost, "touch": touch, "by_size": by_size,
        "hourly_bp": np.nanmean([d["hourly_bp"] for d in days], axis=0).tolist(),
        "roll_vs_true": [{"roll": d["roll_bp"], "quoted": d["spread_bp"], "effective": d["eff_bp"]}
                         for d in days],
    }


def micro_report(out: Path) -> dict:
    thin, rank, tried = thin_symbol()
    syms = [*symbols.MAJORS, thin]
    days = binance.sample_days()
    res, orders_walk = {}, {}
    for sym in syms:
        per_day, all_orders = [], []
        for d in days:
            r, o = day_stats(sym, d)
            r["eff_bp"] = _wmean(o["eff"], o["notional"])
            per_day.append(r)
            all_orders.append(o)
        allo = pd.concat(all_orders, ignore_index=True)
        res[sym] = summarise(per_day, allo)
        walk = ~allo["at_touch"]
        orders_walk[sym] = (float(walk.mean()),
                            float(allo.loc[walk, "notional"].sum() / allo["notional"].sum()))
    payload = {"symbols": syms, "days": [d.isoformat() for d in days], "thin_rank": rank,
               "thin_tried": tried, "stats": res}
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "micro.json").write_text(json.dumps(_nulls(payload), allow_nan=False))
    _micro_charts(out, payload)
    p = {"sample days": f"{len(days)} ({days[0]} to {days[-1]})",
         "thin pick": f"{thin} (volume rank {rank}; {len(tried)} candidates measured)",
         "candidates at 2+ ticks (first rule)":
             f"{sum((t['median_ticks'] or 0) >= 2 for t in tried)} of "
             f"{sum(v is not None and v == v for v in (t['median_bp'] for t in tried))} "
             f"measured ({len(tried)} in the top 30; the rest have no files those days)"}
    for sym in syms:
        s, c = res[sym], res[sym]["cost"]
        p[sym] = (f"tick {'/'.join(f'{t:g}' for t in s['ticks'])}; spread {s['spread_bp']:.3f} bp "
                  f"= {s['spread_ticks']:.2f} ticks "
                  f"(1 tick {s['one_tick']:.1%} of the time); {s['orders']:,} taker orders, "
                  f"{s['at_touch']:.1%} at the touch; crossed quotes {s['crossed']}, "
                  f"off-grid bid/ask prices {s['off_grid']:,}")
        p[f"{sym} cost bp"] = (f"effective {c['effective']:.3f}; impact 1s/10s/60s "
                               f"{c['impact_1s']:.3f}/{c['impact_10s']:.3f}/{c['impact_60s']:.3f}; "
                               f"realised 1s/10s/60s {c['realised_1s']:.3f}/"
                               f"{c['realised_10s']:.3f}/{c['realised_60s']:.3f}")
        tc = s["touch"]
        p[f"{sym} at the touch"] = (f"{tc['notional_share']:.1%} of notional; effective "
                                    f"{tc['effective']:.3f}, impact 60s {tc['impact_60s']:.3f}, "
                                    f"realised 60s {tc['realised_60s']:+.3f}")
        p[f"{sym} at the touch, without ms where both sides traded"] = (
            f"{tc['ambiguous_share']:.1%} of orders left out; "
            f"effective {tc['clean_effective']:.3f}, "
            f"impact 60s {tc['clean_impact_60s']:.3f}")
        hb = np.array(s["hourly_bp"]) / s["spread_bp"]
        top2 = np.argsort(hb)[-2:][::-1]
        p[f"{sym} widest hours (UTC)"] = ", ".join(f"{h}:00 {hb[h]:.2f}x median" for h in top2)
        walk = orders_walk[sym]
        p[f"{sym} walking orders"] = f"{walk[0]:.1%} of orders, {walk[1]:.1%} of notional"
        p[f"{sym} by size"] = "; ".join(
            f"Q{b['quintile']} ~{b['median_notional']:,.0f} USDT eff {b['effective']:.2f} "
            f"imp60 {b['impact_60s']:.2f}" for b in s["by_size"])
        p[f"{sym} Roll"] = (f"median {s['roll_bp']:.3f} bp vs quoted {s['spread_bp']:.3f} and "
                            f"effective {s['daily_effective_bp']:.3f} "
                            f"(NaN days {s['roll_nan_days']})")
    return p


def _micro_charts(out: Path, d: dict) -> None:
    syms, st = d["symbols"], d["stats"]
    colors = plots.SERIES
    # 1. impact against horizon, largest and smallest size quintile, per symbol
    fig, axes = plt.subplots(1, len(syms), figsize=(12, 4), sharey=False)
    for ax, sym in zip(axes, syms, strict=True):
        hs = [0, 1, 10, 60]
        for b, col in ((st[sym]["by_size"][0], colors[0]), (st[sym]["by_size"][-1], colors[1])):
            y = [0] + [b[f"impact_{h}s"] for h in hs[1:]]
            ax.plot(hs, y, color=col, lw=2, marker="o", ms=4,
                    label=f"~{b['median_notional']:,.0f} USDT orders")
        ax.axhline(st[sym]["cost"]["effective"], color=plots.MUTED, ls="--", lw=1,
                   label="average effective spread")
        ax.set_title(sym)
        ax.set_xlabel("Seconds after the trade")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    axes[0].set_ylabel("Mid move the taker's way (bp)")
    fig.suptitle("After a trade, the mid moves the taker's way", x=0.01, ha="left")
    fig.tight_layout()
    plots.save(fig, out, "impact")
    # 2. a fill at the touch: what the maker earns against how far the mid then moves
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(syms))
    eff = [st[s]["touch"]["effective"] for s in syms]
    imp = [st[s]["touch"]["impact_60s"] for s in syms]
    ax.bar(x - 0.2, eff, 0.38, color=colors[0], label="spread earned on the fill")
    ax.bar(x + 0.2, imp, 0.38, color=colors[1], label="mid move against the maker in 60 s")
    ax.axhline(0, color=plots.TEXT, lw=0.8)
    ax.set_xticks(x, syms)
    ax.set_ylabel("bp of the mid")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.set_title("A fill at the best price: the move outweighs the spread", loc="left")
    fig.tight_layout()
    plots.save(fig, out, "decomposition")
    # 3. spread by hour of day
    fig, ax = plt.subplots(figsize=(8, 4))
    for sym, col in zip(syms, colors, strict=False):
        h = np.array(st[sym]["hourly_bp"]) / st[sym]["spread_bp"]
        ax.plot(range(24), h, color=col, lw=2, label=sym)
    ax.axhline(1, color=plots.MUTED, lw=1, ls="--")
    ax.set_xlabel("Hour of day (UTC)")
    ax.set_ylabel("Quoted spread / its daily median")
    ax.legend(fontsize=9)
    ax.set_title("Spread through the day", loc="left")
    fig.tight_layout()
    plots.save(fig, out, "hourly")
    # 4. Roll against the true spread, per day
    fig, ax = plt.subplots(figsize=(6, 5))
    for sym, col in zip(syms, colors, strict=False):
        r = [x for x in st[sym]["roll_vs_true"] if x["roll"] == x["roll"]]
        ax.scatter([x["effective"] for x in r], [x["roll"] for x in r], s=28, color=col, label=sym)
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], color=plots.MUTED, ls="--", lw=1, label="Roll = true")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("True effective spread, daily (bp)")
    ax.set_ylabel("Roll estimate from trade prices (bp)")
    ax.legend(fontsize=9)
    ax.set_title("Roll's estimate against the true spread", loc="left")
    fig.tight_layout()
    plots.save(fig, out, "roll")


PAPER_TABLES = {  # Avellaneda-Stoikov 2008, Tables 1-3: spread, profit, sd profit, final q, sd q
    (0.1, "inventory"): (1.49, 65.0, 6.6, 0.08, 2.9),
    (0.1, "symmetric"): (1.49, 68.4, 12.7, 0.26, 8.4),
    (0.01, "inventory"): (1.35, 68.6, 8.7, 0.12, 5.1),
    (0.01, "symmetric"): (1.35, 68.8, 12.8, 0.09, 8.7),
    (1.0, "inventory"): (3.02, 31.4, 5.0, 0.02, 1.7),
    (1.0, "symmetric"): (3.02, 44.0, 11.0, 0.00, 5.1),
}
N_MODEL = 10_000


def model_report(out: Path) -> dict:
    rows, runs = [], {}
    for g in (0.01, 0.1, 1.0):
        p = dict(sim.PAPER, gamma=g)
        u = np.random.default_rng(20261129).random((sim.steps(p), N_MODEL, 3))
        for st in sim.STRATEGIES:
            r = sim.simulate(st, p, u)  # same randomness for every strategy: a paired comparison
            runs[(g, st)] = r
            rows.append({"gamma": g, "strategy": st, "spread": r["spread"],
                         "profit": float(r["profit"].mean()), "sd_profit": float(r["profit"].std()),
                         "final_q": float(r["final_q"].mean()), "sd_q": float(r["final_q"].std()),
                         "fills": float(r["fills"].mean()),
                         "paper": PAPER_TABLES.get((g, st))})
    Q = 20
    db, da = quoting.glft_exact(Q, 0.1, 2.0, 140, 1.5, tau=50.0)
    ab, aa = quoting.glft_approx(0, 0.1, 2.0, 140, 1.5)
    gap = {"exact_bid": float(db[Q]), "approx_bid": float(ab), "rel": float(db[Q] / ab - 1)}
    qs = np.arange(-6, 7)
    ex_b, ex_a = quoting.glft_exact(10, 0.1, 2.0, 140, 1.5, tau=0.5)
    ap_b, ap_a = quoting.glft_approx(qs, 0.1, 2.0, 140, 1.5)
    as_b = -(np.array(quoting.as_quotes(0.0, qs, 0.1, 2.0, 0.5, 1.5))[0])
    curves = {"q": qs.tolist(), "as_bid": as_b.tolist(), "glft_bid": ex_b[qs + 10].tolist(),
              "approx_bid": np.asarray(ap_b).tolist()}
    hist = {st: np.round(runs[(0.1, st)]["profit"], 2).tolist()[:3000] for st in sim.STRATEGIES}
    payload = {"n": N_MODEL, "params": sim.PAPER, "rows": rows, "glft_gap": gap, "curves": curves,
               "hist": hist}
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "model.json").write_text(json.dumps(_nulls(payload)))
    _model_charts(out, runs, curves)
    pr = {"paths": f"{N_MODEL:,} per row, same random numbers for each strategy",
          "params": "s0 100, T 1, sigma 2, dt 0.005, k 1.5, A 140, GLFT Q 10"}
    for r in rows:
        ppr = r["paper"]
        paper = (f" | paper {ppr[0]:.2f} {ppr[1]:.1f} ±{ppr[2]:.1f} q {ppr[3]:+.2f} ±{ppr[4]:.1f}"
                 if ppr else "")
        pr[f"gamma {r['gamma']:g} {r['strategy']}"] = (
            f"spread {r['spread']:.2f}, profit {r['profit']:.1f} ±{r['sd_profit']:.1f}, "
            f"final q {r['final_q']:+.2f} ±{r['sd_q']:.1f}, fills {r['fills']:.0f}{paper}")
        ratio = r["profit"] / r["sd_profit"]
        pr[f"gamma {r['gamma']:g} {r['strategy']} profit/sd"] = f"{ratio:.1f}"
    pr["bid distance below mid by inventory (gamma 0.1, tau 0.5)"] = "; ".join(
        f"q {q:+d}: AS {a:+.2f}, GLFT {g:+.2f}"
        for q, a, g in zip(curves["q"], curves["as_bid"], curves["glft_bid"], strict=True))
    for gm in (0.1, 1.0):
        eb, _ = quoting.glft_exact(10, gm, 2.0, 140, 1.5, tau=0.5)
        ab_, _ = quoting.glft_approx(qs, gm, 2.0, 140, 1.5)
        pr[f"GLFT closed form vs exact, q -6..6, tau 0.5, gamma {gm:g}"] = (
            f"largest bid gap {np.max(np.abs(eb[qs + 10] / ab_ - 1)):.1%}")
    pr["GLFT exact vs approx, q=0, tau 50"] = (f"bid distance {gap['exact_bid']:.3f} vs "
                                               f"{gap['approx_bid']:.3f} ({gap['rel']:+.1%})")
    return pr


def _model_charts(out: Path, runs: dict, curves: dict) -> None:
    c = plots.SERIES
    names = {"inventory": "Avellaneda-Stoikov", "symmetric": "symmetric", "glft": "GLFT (exact)"}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bins = np.linspace(20, 110, 61)
    for st, col in zip(sim.STRATEGIES, (c[0], c[1], c[2]), strict=True):
        ax.hist(runs[(0.1, st)]["profit"], bins=bins, histtype="step", lw=2, color=col,
                label=names[st])
    ax.set_xlabel("Profit at the end of the day")
    ax.set_ylabel("Simulated days")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    ax.set_title("Same market (γ 0.1): leaning on inventory narrows the range", loc="left")
    fig.tight_layout()
    plots.save(fig, out, "profit")

    r = runs[(0.1, "inventory")]["path"]
    t = np.arange(len(r["s"])) * sim.PAPER["dt"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(t, r["ask"], color=c[1], lw=1.2, label="ask")
    a1.plot(t, r["s"], color=plots.TEXT, lw=1.5, label="mid")
    a1.plot(t, r["bid"], color=c[0], lw=1.2, label="bid")
    a1.set_ylabel("Price")
    a1.legend(fontsize=9, ncol=3, loc="upper left", frameon=False)
    a1.set_title("One simulated day: quotes lean away from the inventory", loc="left")
    a2.step(t, r["q"], color=c[2], lw=1.5, where="post")
    a2.axhline(0, color=plots.MUTED, lw=0.8)
    a2.set_ylabel("Inventory")
    a2.set_xlabel("Time (fraction of the day)")
    fig.tight_layout()
    plots.save(fig, out, "path")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    q = curves["q"]
    ax.plot(q, curves["as_bid"], color=c[0], lw=2, marker="o", ms=4, label="Avellaneda-Stoikov")
    ax.plot(q, curves["glft_bid"], color=c[2], lw=2, marker="o", ms=4, label="GLFT exact")
    ax.plot(q, curves["approx_bid"], color=c[2], lw=1.5, ls="--", label="GLFT closed form")
    ax.axhline(0, color=plots.MUTED, lw=0.8)
    ax.set_xlabel("Inventory (units held)")
    ax.set_ylabel("Bid distance below the mid")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    ax.set_title("The longer you are, the lower you bid (γ 0.1, half the day left)", loc="left")
    fig.tight_layout()
    plots.save(fig, out, "lean")


DELTAS = {"BTCUSDT": np.arange(0, 6.01, 0.25), "ETHUSDT": np.arange(0, 6.01, 0.25),
          "TRBUSDT": np.arange(0, 30.01, 1.0)}
ORDER_USDT = 100.0
MARK_S = (1, 10, 60)


def fill_day(sym: str, day: dt.date) -> tuple[pd.DataFrame, list[float]]:
    """Fills of 10-second placements on both sides and the day's reach rates; cached."""
    base = derived() / "fills" / sym / day.isoformat()
    if base.with_suffix(".json").exists():
        return pd.read_parquet(base.with_suffix(".parquet")), json.loads(
            base.with_suffix(".json").read_text())
    q, _ = micro.clean(binance.quotes(sym, day))
    t = binance.trades(sym, day)
    qt = micro.quoted(q)
    times = fills.place_times(q)
    size = ORDER_USDT / float(qt["mid"].median())
    parts = []
    for side in ("bid", "ask"):
        o = fills.simulate_fills(fills.orders_at_touch(q, times, side, size), q, t, side, size)
        o["side"] = side
        o["mid0"] = micro.mid_after(qt, o["t0"].to_numpy(), 0)
        for r in fills.RULES:
            ft = o[f"t_{r}"].to_numpy()
            for h in MARK_S:
                m = micro.mid_after(qt, np.nan_to_num(ft, nan=0).astype(np.int64), h * 1000)
                o[f"mk{h}_{r}"] = np.where(np.isnan(ft), np.nan,
                                           fills.markout_bp(o["price"].to_numpy(), side, m))
        parts.append(o)
    out = pd.concat(parts, ignore_index=True)
    ts = q["ts"].to_numpy()
    rates = fills.reach_rates(q, t, DELTAS[sym], start=int(ts[0]), end=int(ts[-1])).tolist()
    base.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(base.with_suffix(".parquet"), index=False)
    base.with_suffix(".json").write_text(json.dumps(rates))
    return out, rates


def fills_report(out: Path) -> dict:
    thin, _, _ = thin_symbol()
    syms, days = [*symbols.MAJORS, thin], binance.sample_days()
    res, pr = {}, {"placements": "one every 10 s per side, joining the back of the best level, "
                                 f"{ORDER_USDT:.0f} USDT; fills within 60 s"}
    for sym in syms:
        got = [fill_day(sym, d) for d in days]
        o = pd.concat([g[0] for g in got], ignore_index=True)
        rates = np.array([g[1] for g in got])
        d = DELTAS[sym]
        rules = {}
        for r in fills.RULES:
            f = o[f"t_{r}"].notna()
            wait = (o.loc[f, f"t_{r}"] - o.loc[f, "t0"]) / 1000
            early = f & (o["t_through"].isna() | (o[f"t_{r}"] < o["t_through"]))
            rules[r] = {"fill_rate": float(f.mean()), "median_wait_s": float(wait.median()),
                        **{f"markout_{h}s": float(o.loc[f, f"mk{h}_{r}"].mean()) for h in MARK_S},
                        # per placement: unfilled orders count as 0
                        "per_order_60s": float(o[f"mk60_{r}"].fillna(0).mean()),
                        "share_before_through": float(early.sum() / f.sum()),
                        "markout_before_through": float(o.loc[early, f"mk60_{r}"].mean())
                        if early.any() else float("nan")}
        thr = o["t_through"].notna()
        through_mk = float(o.loc[thr, "mk60_through"].mean())
        lo = d > 0  # δ = 0 counts any trade at all; the fit is for distances beyond the mid
        A, k = fills.fit_intensity(d[lo], rates.mean(axis=0)[lo])
        errs, preds, zeros = [], [], 0
        for fit_days, test_days in fills.day_blocks(list(range(len(days))), 4):
            a_, k_ = fills.fit_intensity(d[lo], rates[fit_days].mean(axis=0)[lo])
            obs = rates[test_days].mean(axis=0)
            pred = a_ * np.exp(-k_ * d)
            okk = (obs > 0) & lo
            errs.append(float(np.median(np.abs(np.log(pred[okk] / obs[okk])))))
            zeros += int(((obs == 0) & lo).sum())
            preds.append({"test_days": test_days, "pred": pred.tolist(), "obs": obs.tolist()})
        fit_all = A * np.exp(-k * d)
        obs_all = rates.mean(axis=0)
        ok_all = (obs_all > 0) & lo
        res[sym] = {"orders": len(o), "rules": rules, "A": A, "k": k, "deltas": d.tolist(),
                    "obs": obs_all.tolist(), "fit": fit_all.tolist(), "blocks": preds,
                    "heldout_err": float(np.median(errs)), "block_errs": errs,
                    "through_markout_60s": through_mk,
                    "insample_err": float(np.median(np.abs(np.log(fit_all[ok_all]
                                                                  / obs_all[ok_all]))))}
        rr = res[sym]["rules"]
        pr[f"{sym} fill rate in 60 s"] = ", ".join(f"{r} {rr[r]['fill_rate']:.1%}"
                                                   for r in fills.RULES)
        pr[f"{sym} median wait (s)"] = ", ".join(f"{r} {rr[r]['median_wait_s']:.1f}"
                                                  for r in fills.RULES)
        pr[f"{sym} gain per placement, 60s (bp, unfilled = 0)"] = ", ".join(
            f"{r} {rr[r]['per_order_60s']:+.2f}" for r in fills.RULES)
        pr[f"{sym} fills without a trade-through"] = ", ".join(
            f"{r} {rr[r]['share_before_through']:.0%} of fills at "
            f"{rr[r]['markout_before_through']:+.2f}"
            for r in ("fifo", "capped", "touch")) + f"; traded-through fills {through_mk:+.2f}"
        for h in MARK_S:
            pr[f"{sym} markout {h}s (bp)"] = ", ".join(f"{r} {rr[r][f'markout_{h}s']:+.2f}"
                                                       for r in fills.RULES)
        pr[f"{sym} intensity"] = (f"A {A:.3f}/s, k {k:.3f} per bp; typical miss on unseen days "
                                  f"x{np.exp(res[sym]['heldout_err']):.2f}, on fitted days "
                                  f"x{np.exp(res[sym]['insample_err']):.2f} "
                                  f"({len(o):,} placements)")
        pr[f"{sym} held-out blocks"] = (", ".join(f"x{np.exp(e):.2f}" for e in errs)
                                        + f"; zero-rate cells left out {zeros}")
        pr[f"{sym} observed / fit"] = ", ".join(
            f"{dd:g} bp x{ob / fi:.2f}" for dd, ob, fi in zip(d, obs_all, fit_all, strict=True)
            if dd in (d[1], d[len(d) // 2], d[-1]))
    payload = {"symbols": syms, "rules": list(fills.RULES), "stats": res}
    (DOCS / "fills.json").write_text(json.dumps(_nulls(payload)))
    _fills_charts(out, payload)
    return pr


def _fills_charts(out: Path, d: dict) -> None:
    syms, st, c = d["symbols"], d["stats"], plots.SERIES
    names = {"through": "trade-through", "fifo": "queue (FIFO)", "capped": "queue, capped",
             "touch": "any touch trade"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    x = np.arange(len(syms))
    w = 0.2
    for j, r in enumerate(fills.RULES):
        a1.bar(x + (j - 1.5) * w, [st[s]["rules"][r]["fill_rate"] * 100 for s in syms], w,
               color=c[j], label=names[r])
        a2.bar(x + (j - 1.5) * w, [st[s]["rules"][r]["per_order_60s"] for s in syms], w,
               color=c[j])
    a1.set_xticks(x, syms)
    a2.set_xticks(x, syms)
    a1.set_ylabel("Filled within 60 s (%)")
    a2.set_ylabel("Gain per order placed, 60 s on (bp)")
    a2.axhline(0, color=plots.TEXT, lw=0.8)
    a1.set_title("How often a quote at the best price fills", loc="left")
    a2.set_title("…and what each order placed earns", loc="left")
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    plots.save(fig, out, "fillrules")

    fig, axes = plt.subplots(1, len(syms), figsize=(12, 4))
    for ax, s in zip(axes, syms, strict=True):
        dd = np.array(st[s]["deltas"])
        ax.semilogy(dd, st[s]["obs"], "o", ms=4, color=c[0], label="observed (16 days)")
        ax.semilogy(dd, st[s]["fit"], color=c[1], lw=2, label="A·e^(−kδ) fit")
        for b in st[s]["blocks"]:
            ax.semilogy(dd, b["pred"], color=c[1], lw=0.8, alpha=0.5)
        ax.set_title(s)
        ax.set_xlabel("Distance from the mid (bp)")
    axes[0].set_ylabel("Trades reaching it, per second")
    axes[0].legend(fontsize=8, loc="lower left", frameon=False)
    fig.tight_layout()
    plots.save(fig, out, "intensity")


def _intensity(sym: str) -> tuple[float, float]:
    f = json.loads((DOCS / "fills.json").read_text())["stats"][sym]
    return f["A"], f["k"]


def run_variants(sym: str, days: list, level: float, **over) -> pd.DataFrame:
    """Daily P&L (USDT) and parts for every variant over `days`."""
    A, k = _intensity(sym)
    rows = []
    for d in days:
        prep = backtest.prepare(sym, d)
        fund = backtest.funding(sym, d)
        lat = over.get("latency", backtest.MAIN_LATENCY)
        for name, v in backtest.variants().items():
            if over.get("only") and name != over["only"]:
                continue
            extra = {key: val for key, val in over.items() if key not in ("latency", "only")}
            p = backtest.params(sym, prep["tick"], A, k, level, **v, **extra)
            r = engine.run_day(prep[lat], p, fund)
            rows.append({"day": d.isoformat(), "variant": name, **r})
    return pd.DataFrame(rows)


def backtest_report(out: Path) -> dict:
    thin, _, _ = thin_symbol()
    syms, days = [*symbols.MAJORS, thin], backtest.fit_days()
    pr = {"fit days": f"{len(days)} ({days[0]} to {days[-1]}), 12 variants, latency "
                      f"{backtest.MAIN_LATENCY} ms, maker {backtest.MAKER:.2%} taker "
                      f"{backtest.TAKER:.2%}, pessimistic fills"}
    res = {}
    for sym in syms:
        level = backtest.pull_level(sym, days)
        df = run_variants(sym, days, level)
        daily = df.pivot(index="day", columns="variant", values="pnl")
        g = gate.gate(daily)
        ch = g["chosen"]
        c = df[df["variant"] == ch]
        side = {}
        for label, over in (("maker 0", {"maker": 0.0}), ("maker 0.01%", {"maker": 0.0001}),
                            ("optimistic fills", {"optimistic": True}),
                            ("latency 50 ms", {"latency": 50}),
                            ("latency 1000 ms", {"latency": 1000})):
            side[label] = float(run_variants(sym, days, level, only=ch, **over)["pnl"].mean())
        zero = run_variants(sym, days, level, only=ch, maker=0.0)
        tot = zero["notional"].sum()
        breakeven = float(zero["pnl"].sum() / tot) if tot else 0.0
        res[sym] = {"pull_level": level, "gate": g, "chosen": ch,
                    "variants": {v: {"mean": float(daily[v].mean()), "sd": float(daily[v].std()),
                                     "sharpe": float(daily[v].mean() / daily[v].std())}
                                 for v in daily},
                    "parts": {k_: float(c[k_].mean()) for k_ in
                              ("pnl", "spread", "inventory", "fees", "funding", "fills",
                               "notional")},
                    "side": side, "breakeven_maker": breakeven, "daily": daily[ch].tolist(),
                    "days": daily.index.tolist()}
        pr[f"{sym} chosen"] = (f"{ch}: {c['pnl'].mean():+.2f} USDT/day (sd {c['pnl'].std():.2f}), "
                               f"{c['fills'].mean():.0f} fills/day, gate "
                               f"{'PASS' if g['pass'] else 'FAIL'} (daily Sharpe "
                               f"{g['sharpe_daily']:+.3f} vs bar {g['bar_daily']:.3f}, DSR "
                               f"{g['dsr']:.3f})")
        pp = res[sym]["parts"]
        pr[f"{sym} chosen parts (USDT/day)"] = (f"spread {pp['spread']:+.2f}, inventory "
                                                f"{pp['inventory']:+.2f}, fees {-pp['fees']:+.2f}, "
                                                f"funding {-pp['funding']:+.2f}")
        pr[f"{sym} beside (USDT/day)"] = ", ".join(f"{k_} {v:+.2f}" for k_, v in side.items())
        pr[f"{sym} break-even maker fee"] = f"{breakeven:+.4%} (negative = needs a rebate)"
        pr[f"{sym} all variants (mean USDT/day)"] = ", ".join(
            f"{v} {res[sym]['variants'][v]['mean']:+.2f}" for v in daily)
    (DOCS / "backtest.json").write_text(json.dumps(_nulls({"symbols": syms, "stats": res})))
    _backtest_charts(out, syms, res)
    return pr


def _backtest_charts(out: Path, syms: list, res: dict) -> None:
    c = plots.SERIES
    fig, ax = plt.subplots(figsize=(8, 4.4))
    parts = ("spread", "inventory", "fees", "funding")
    x = np.arange(len(syms))
    for j, part in enumerate(parts):
        vals = [res[s]["parts"][part] * (-1 if part in ("fees", "funding") else 1) for s in syms]
        ax.bar(x + (j - 1.5) * 0.2, vals, 0.2, color=c[j], label={
            "spread": "spread earned", "inventory": "inventory moves", "fees": "fees",
            "funding": "funding"}[part])
    ax.axhline(0, color=plots.TEXT, lw=0.8)
    ax.set_xticks(x, syms)
    ax.set_ylabel("USDT per day (100 USDT orders)")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
    ax.set_title("Where the chosen variant's money goes (fit zone)", loc="left")
    fig.tight_layout()
    plots.save(fig, out, "backtest_parts")


RUNS = Path("runs")
CHECK_SYMS = ("BTCUSDT", "ETHUSDT")


def block_bootstrap_p(x: np.ndarray, block: int = 5, draws: int = 10_000,
                      seed: int = backtest.SEED_CHECK) -> float:
    """One-sided p for mean > 0: share of block-resampled means of the centred series that reach
    the observed mean (moving blocks of `block` days)."""
    x = np.asarray(x, float)
    n, rng = len(x), np.random.default_rng(seed)
    c = x - x.mean()
    starts = rng.integers(0, n - block + 1, size=(draws, -(-n // block)))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    return float((c[idx].mean(axis=1) >= x.mean()).mean())


def check_report(out: Path) -> dict:
    """The once-only check on the check zone. Writes runs/check.json; refuses to run again."""
    path = RUNS / "check.json"
    if path.exists():
        saved = json.loads(path.read_text())
        return {"already run": f"{saved['ran']} (runs/check.json); not run again",
                **saved["printed"]}
    bt = json.loads((DOCS / "backtest.json").read_text())
    days = backtest.check_days()
    printed, res = {"check days": f"{len(days)} ({days[0]} to {days[-1]})"}, {}
    for sym in bt["symbols"]:
        st = bt["stats"][sym]
        ch, level = st["chosen"], st["pull_level"]
        df = run_variants(sym, days, level, only=ch)
        x = df["pnl"].to_numpy()
        p = block_bootstrap_p(x)
        passed = bool(x.mean() > 0 and p < 0.05)
        side = {lab: float(run_variants(sym, days, level, only=ch, **o)["pnl"].mean())
                for lab, o in (("maker 0", {"maker": 0.0}),
                               ("optimistic fills", {"optimistic": True}))}
        least = max(st["variants"], key=lambda v: st["variants"][v]["mean"])  # fit zone
        side[f"least-loss variant {least}"] = float(
            run_variants(sym, days, level, only=least)["pnl"].mean())
        res[sym] = {"chosen": ch, "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "p": p,
                    "pass": passed, "deciding": sym in CHECK_SYMS, "side": side,
                    "daily": x.tolist(), "days": df["day"].tolist(),
                    "parts": {k_: float(df[k_].mean()) for k_ in
                              ("spread", "inventory", "fees", "funding", "fills")}}
        tag = ("PASS" if passed else "FAIL") if sym in CHECK_SYMS else "beside, not deciding"
        printed[f"{sym} {ch}"] = (f"{x.mean():+.2f} USDT/day (sd {x.std(ddof=1):.2f}), "
                                  f"p {p:.3f}: {tag}")
        printed[f"{sym} beside (USDT/day)"] = ", ".join(f"{k_} {v:+.2f}" for k_, v in side.items())
    RUNS.mkdir(exist_ok=True)
    path.write_text(json.dumps(_nulls({"ran": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                                       "results": res, "printed": printed}), indent=1))
    (DOCS / "check.json").write_text(path.read_text())
    return printed


def checkview_report(out: Path) -> dict:
    """Charts and numbers from the saved runs/check.json (never recomputes)."""
    saved = json.loads((RUNS / "check.json").read_text())
    bt = json.loads((DOCS / "backtest.json").read_text())
    res = saved["results"]
    pr = {"ran": saved["ran"], **saved["printed"]}
    for sym, r in res.items():
        fz = bt["stats"][sym]["parts"]
        rp = r["parts"]
        pr[f"{sym} fit zone vs check (USDT/day)"] = (
            f"{fz['pnl']:+.2f} vs {r['mean']:+.2f}; check parts spread {rp['spread']:+.2f}, "
            f"inventory {rp['inventory']:+.2f}, fees {-rp['fees']:+.2f}")
    c = plots.SERIES
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for j, (sym, r) in enumerate(res.items()):
        x = j + np.random.default_rng(j).uniform(-0.15, 0.15, len(r["daily"]))
        ax.scatter(x, r["daily"], s=22, color=c[j], label=sym)
        ax.hlines(r["mean"], j - 0.3, j + 0.3, color=plots.TEXT, lw=2)
    ax.axhline(0, color=plots.MUTED, lw=1, ls="--")
    ax.set_xticks(range(len(res)), list(res))
    ax.set_ylabel("Profit per check day (USDT)")
    ax.set_title("The once-only check, Jan-Mar 2024: every symbol loses", loc="left")
    fig.tight_layout()
    plots.save(fig, out, "check")
    return pr


def tickfix_report(out: Path) -> dict:
    """Effect of the whole-tick fill comparison (review fix) on the fit-zone days only: the
    pre-registered check ran with the float comparison and is not recomputed."""
    bt = json.loads((DOCS / "backtest.json").read_text())
    days, pr = backtest.fit_days(), {}
    for sym in bt["symbols"]:
        st = bt["stats"][sym]
        old = run_variants(sym, days, st["pull_level"], only=st["chosen"], grid=False)
        new = run_variants(sym, days, st["pull_level"], only=st["chosen"], grid=True)
        pr[f"{sym} {st['chosen']} (fit days)"] = (
            f"float {old['pnl'].mean():+.2f} USDT/day, {old['fills'].mean():.0f} fills; whole "
            f"ticks {new['pnl'].mean():+.2f}, {new['fills'].mean():.0f} fills")
    return pr


def live_report(out: Path) -> dict:
    """Saved paper sessions (data/live): results, offline replay, arrival delays, and P&L per hour
    against the backtest's per-hour rate."""
    root = binance.data_dir().parent / "live"
    sessions = sorted(root.glob("*/session.json")) if root.exists() else []
    if not sessions:
        return {"sessions": "none yet: run `mm paper`"}
    bt = json.loads((DOCS / "backtest.json").read_text())["stats"]
    chk = json.loads((RUNS / "check.json").read_text())["results"]
    pr, rows = {}, []
    for path in sessions:
        info = json.loads(path.read_text())
        q = pd.read_parquet(path.parent / "quotes.parquet")
        tr = pd.read_parquet(path.parent / "trades.parquet")
        lat = info["latency_ms"]
        st = steps.reduce_day(q, tr, lat, start=info["first_t"], end=info["next_t"] + lat)
        fund = [(int(k), v) for k, v in info["funding"].items()]
        for name, r in info["results"].items():
            if r.get("reason") == "loss":
                match = "stopped by the loss limit (replay not comparable)"
            else:
                off = engine.run_day(st, info["params"][name], fund)
                ok = abs(off["pnl"] - r["pnl"]) < 1e-6 and off["fills"] == r["fills"]
                match = (f"live {r['pnl']:+.4f}, replay {off['pnl']:+.4f}, {off['fills']} fills "
                         f"({'same' if ok else 'DIFFERENT'})")
            sym = info["symbol"]
            hours = (info["steps"] if "stopped_at" not in r else
                     (r["stopped_at"] - info["first_t"]) // 1000 + 1) / 3600
            ref_fit = bt[sym]["variants"][name]["mean"] / 24
            ref_chk = (chk[sym]["mean"] / 24 if chk[sym]["chosen"] == name else None)
            rows.append({"session": path.parent.name, "symbol": sym, "variant": name,
                         "hours": hours, "pnl": r["pnl"], "fills": r["fills"],
                         "pnl_per_hour": r["pnl"] / hours, "fit_per_hour": ref_fit,
                         "check_per_hour": ref_chk, "reason": r["reason"]})
            pr[f"{path.parent.name} {name}"] = (
                f"{hours:.2f} h, {r['pnl']:+.2f} USDT ({r['pnl'] / hours:+.2f}/h; 2023 days "
                f"{ref_fit:+.2f}/h"
                + (f", 2024 check {ref_chk:+.2f}/h" if ref_chk is not None else "")
                + f"), {r['fills']} fills, ended {r['reason']}; {match}")
        lg = info["lags"]
        pr[f"{path.parent.name} arrival delay (ms, incl. clock offset)"] = (
            f"book p50 {lg['book'].get('p50', float('nan')):.0f} p95 "
            f"{lg['book'].get('p95', float('nan')):.0f}; trades p50 "
            f"{lg['trade'].get('p50', float('nan')):.0f} p95 "
            f"{lg['trade'].get('p95', float('nan')):.0f}"
            f"; {lg['books']:,} books, {lg['trades']:,} trades, out of order "
            f"{lg['book_out_of_order']}; reconnects {lg.get('reconnects', 'not recorded')}, "
            f"arrived after their window was settled: books "
            f"{lg.get('late_books', 'not recorded')}, trades "
            f"{lg.get('late_trades', 'not recorded')}")
    (DOCS / "live.json").write_text(json.dumps(_nulls({"rows": rows})))
    _live_chart(out, rows)
    return pr


def _live_chart(out: Path, rows: list) -> None:
    c = plots.SERIES
    rows = sorted(rows, key=lambda r: (r["symbol"], r["variant"], -r["hours"]))
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.9 * len(rows)))
    y = np.arange(len(rows))
    sets = (("pnl_per_hour", "live paper session"), ("fit_per_hour", "2023 backtest days"),
            ("check_per_hour", "2024 check days"))
    for j, (key, label) in enumerate(sets):
        vals = [np.nan if r[key] is None else r[key] for r in rows]
        ax.barh(y + (j - 1) * 0.26, vals, 0.26, color=c[j], label=label)
    ax.axvline(0, color=plots.TEXT, lw=0.8)
    ax.set_yticks(y, [f"{r['symbol']} {r['variant']}\n{r['hours'] * 60:.0f}-min session"
                      for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("USDT per hour (100 USDT orders)")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False)
    ax.set_title("Live paper loss per hour against the backtest", loc="left")
    fig.tight_layout()
    plots.save(fig, out, "live")


def sqrt_orders() -> pd.DataFrame:
    """Topic-1 aggressor orders with Q/ADV and that month's daily volatility (ADV = median daily
    quote volume of the month)."""
    thin, _, _ = thin_symbol()
    rows = []
    for sym in [*symbols.MAJORS, thin]:
        for d in binance.sample_days():
            b = binance.daily_bars(sym, d.isoformat()[:7])
            sig = float(np.std(np.diff(np.log(b["close"].to_numpy(float))), ddof=1))
            o = day_stats(sym, d)[1]
            adv = b["quote_volume"].median()
            rows.append(pd.DataFrame({"symbol": sym, "x": o["notional"] / adv, "sigma_d": sig,
                                      "imp": o["imp60"]}))
    return pd.concat(rows, ignore_index=True)


def estimators_report(out: Path) -> dict:
    """Daily-bar spread estimators scored against true Binance quoted spreads; square-root impact
    fitted on aggressor orders."""
    truth = costs_xs.cross_section()
    months = costs_xs.binance_months(truth)
    sc = costs_xs.score(months)
    so = sqrt_orders()
    fits = {s: costs_xs.fit_sqrt(g) for s, g in so.groupby("symbol")}
    pooled = costs_xs.fit_sqrt(so)
    payload = {"months": months.to_dict("records"), "score": sc,
               "sqrt": {s: {k: v for k, v in f.items() if k != "bins"} for s, f in fits.items()},
               "sqrt_pooled": {k: v for k, v in pooled.items() if k != "bins"},
               "sqrt_bins": pooled["bins"].to_dict("records"),
               "x_quantiles": {str(k): float(v) for k, v in
                               so["x"].quantile([0.5, 0.99, 0.9999]).items()}}
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "estimators.json").write_text(json.dumps(_nulls(payload)))
    _estimator_charts(out, months, pooled)
    pr = {"sample": f"{months['symbol'].nunique()} symbols, {len(months)} symbol-months, "
                    f"{len(truth)} days with quotes (of {len(costs_xs.plan())} planned)",
          "true spread (bp)": f"median {months['truth'].median():.2f}, range "
                              f"{months['truth'].min():.2f} to {months['truth'].max():.2f}",
          "truth noise": f"median day-to-day sd {months['truth_sd'].median():.2f} bp"}
    names = {"roll": "Roll", "cs": "Corwin-Schultz", "ar": "Abdi-Ranaldo", "amihud": "Amihud"}
    for k in ("roll", "cs", "ar", "amihud"):
        r = sc[k]
        line = (f"rank corr with truth {r['spearman']:.2f} (estimates above 0 only "
                f"{r['spearman_pos']:.2f}), with daily vol {r['spearman_vol']:.2f}, "
                f"zero {r['zero_share']:.0%}")
        if "median_ratio" in r:
            line += (f", estimate/truth median {r['median_ratio']:.2f}, median error "
                     f"x{np.exp(r['median_abs_log']):.2f}")
        line += (", held out (other half's fit; zeros at its median): median error "
                 f"x{np.exp(r['calibrated_median_abs_log']):.2f}")
        pr[names[k]] = line
    pr["constant guess (other half's median truth)"] = (
        f"median error x{np.exp(sc['constant']['calibrated_median_abs_log']):.2f}")
    pr["true spread rank corr with daily vol"] = f"{sc['truth_vs_vol']['spearman']:.2f}"
    for s, f in fits.items():
        pr[f"60 s move after aggressor orders {s}"] = (
            f"log-log slope {f['slope']:.2f}, Y at 0.5 (top bins) {f['y']:.2f}, "
                               f"{f['orders']:,} orders")
    pr["pooled"] = (f"log-log slope {pooled['slope']:.2f}, Y at 0.5 (top 3 bins, up to "
                    f"{pooled['x_top']:.1e} of ADV) {pooled['y']:.2f}, power law c "
                    f"{pooled['power_c']:.2f}")
    xq = so["x"].quantile([0.5, 0.99, 0.9999])
    pr["order size / ADV on Binance"] = (f"median {xq[0.5]:.1e}, 99th pct {xq[0.99]:.1e}, "
                                         f"99.99th {xq[0.9999]:.1e}")
    return pr


def _estimator_charts(out: Path, months: pd.DataFrame, pooled: dict) -> None:
    c = plots.SERIES
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, (k, name) in zip(axes, (("roll", "Roll"), ("cs", "Corwin-Schultz"),
                                    ("ar", "Abdi-Ranaldo")), strict=True):
        m = months[months[k] > 0]
        ax.scatter(m[k], m["truth"], s=14, color=c[0], alpha=0.8)
        lim = [0.1, 1000]
        ax.plot(lim, lim, color=plots.MUTED, lw=1, ls="--")
        ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlim(lim), ax.set_ylim(0.05, 100)
        ax.set_xlabel(f"{name} estimate (bp)")
        ax.set_title(f"{name}: {len(months) - len(m)} at 0", loc="left", fontsize=10)
    axes[0].set_ylabel("true quoted spread (bp)")
    fig.suptitle("Daily-bar estimates against the true spread (Binance symbol-months)", x=0.01,
                 ha="left")
    fig.tight_layout()
    plots.save(fig, out, "estimators")


FLAT_BP = 5.0  # the reference model's flat cost: 0.05% a side


def nse_report(out: Path) -> dict:
    """The scored estimators applied to the NSE lake's top 200 (point-in-time, to 2025-11-26):
    per stock-month table saved locally, aggregates printed. Y comes from `mm report estimators`
    (Binance); its transfer to NSE is untested. The spread estimators are shown raw only: on
    Binance none beat a constant guess, so no calibration is applied."""
    est = json.loads((DOCS / "estimators.json").read_text())
    sq = est["sqrt_pooled"]
    y = sq["y"]
    uni = pd.read_parquet(costs_xs.lake_dir() / "universe.parquet")
    t = costs_xs.nse_costs(costs_xs.nse_bars(), uni, y=y, power=(sq["power_c"], sq["slope"]))
    dropped = t.attrs["dropped"]
    t["year"] = t["month"].str[:4]
    path = costs_xs.derived() / "nse_costs.parquet"
    t.to_parquet(path, index=False)
    n_members = len(t) + sum(dropped.values())
    yearly = t.groupby("year").agg(roll=("roll", "median"), cs=("cs", "median"),
                                   ar=("ar", "median"),
                                   imp1=("impact_100000", "median"),
                                   imp10=("impact_1000000", "median"),
                                   pow1=("impact_pow_100000", "median"),
                                   pow10=("impact_pow_1000000", "median"),
                                   adv=("adv", "median")).reset_index()
    tiers = pd.cut(t["rank"], [0, 50, 100, 150, 200], labels=["1-50", "51-100", "101-150",
                                                              "151-200"])
    by_tier = t.groupby(tiers, observed=True).agg(
        imp1=("impact_100000", "median"), imp10=("impact_1000000", "median"),
        cs=("cs", "median")).reset_index(names="tier")
    payload = {"y": y, "yearly": yearly.to_dict("records"),
               "tiers": by_tier.astype({"tier": str}).to_dict("records"), "flat_bp": FLAT_BP}
    (DOCS / "nse.json").write_text(json.dumps(_nulls(payload)))
    _nse_chart(out, yearly)
    pr = {"stock-months": f"{len(t):,} of {n_members:,} (rank at the previous month end, "
                          f"{t['month'].min()} to {t['month'].max()}); left out: no bars "
                          f"{dropped['no_bars']}, under 10 days {dropped['short']}, split or "
                          f"other price adjustment in the month {dropped['action']}; "
                          f"table -> {path}",
          "Y (square-root law, from Binance)": f"{y:.2f}",
          "medians, all stock-months (bp)": (
              f"Roll {t['roll'].median():.1f} (zero {np.mean(t['roll'] <= 0):.0%}), "
              f"Corwin-Schultz {t['cs'].median():.1f} (zero {np.mean(t['cs'] <= 0):.0%}), "
              f"Abdi-Ranaldo {t['ar'].median():.1f} (zero {np.mean(t['ar'] <= 0):.0%})"),
          "impact, square-root law (bp)": (
              f"1 lakh order median {t['impact_100000'].median():.1f} "
              f"(above the flat {FLAT_BP:g} in {np.mean(t['impact_100000'] > FLAT_BP):.0%}); "
              f"10 lakh {t['impact_1000000'].median():.1f} "
              f"(above {np.mean(t['impact_1000000'] > FLAT_BP):.0%})")}
    pr["impact, power law with the Binance slope (bp)"] = (
        f"1 lakh median {t['impact_pow_100000'].median():.1f} (above {FLAT_BP:g}: "
        f"{np.mean(t['impact_pow_100000'] > FLAT_BP):.0%}); 10 lakh "
        f"{t['impact_pow_1000000'].median():.1f} "
        f"(above: {np.mean(t['impact_pow_1000000'] > FLAT_BP):.0%})")
    pr["order size / ADV on NSE"] = (f"1 lakh median {np.median(1e5 / t['adv']):.1e}, "
                                     f"10 lakh {np.median(1e6 / t['adv']):.1e}")
    for _, r in by_tier.iterrows():
        pr[f"rank {r['tier']}"] = (f"impact 1 lakh {r['imp1']:.1f}, 10 lakh {r['imp10']:.1f}; "
                                   f"Corwin-Schultz {r['cs']:.1f}")
    for _, r in yearly.iterrows():
        pr[f"year {r['year']}"] = (f"impact 1 lakh {r['imp1']:.1f} (power law {r['pow1']:.1f}), "
                                   f"10 lakh {r['imp10']:.1f} ({r['pow10']:.1f}), "
                                   f"Corwin-Schultz {r['cs']:.1f}, median ADV "
                                   f"{r['adv'] / 1e7:.0f} cr")
    return pr


def _nse_chart(out: Path, yearly: pd.DataFrame) -> None:
    c = plots.SERIES
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = yearly["year"].astype(int).to_numpy()
    for col, label, color, ls in (("imp10", "10 lakh, square-root law", c[1], "-"),
                                  ("imp1", "1 lakh, square-root law", c[0], "-"),
                                  ("pow10", "10 lakh, Binance slope", c[1], ":"),
                                  ("pow1", "1 lakh, Binance slope", c[0], ":")):
        ax.plot(x, yearly[col], color=color, lw=2, ls=ls, label=label)
    ax.axhline(FLAT_BP, color=plots.MUTED, lw=1, ls="--")
    ax.text(x[0], FLAT_BP + 0.4, "flat cost 0.05%", color=plots.TEXT_2, fontsize=9)
    ax.set_ylabel("bp of the order, median stock-month")
    ax.set_title("Estimated price move from one order, NSE top 200 (two models)", loc="left")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    plots.save(fig, out, "nse")


REPORTS: dict = {"micro": micro_report, "model": model_report, "fills": fills_report,
                 "backtest": backtest_report, "check": check_report,
                 "checkview": checkview_report, "tickfix": tickfix_report,
                 "live": live_report, "estimators": estimators_report,
                 "nse": nse_report}
