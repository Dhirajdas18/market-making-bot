"""`mm report <topic>`: each topic builds its charts into out/ and returns the numbers it prints."""

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mm import binance, micro, plots, symbols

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


REPORTS: dict = {"micro": micro_report}
