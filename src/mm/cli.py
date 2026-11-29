"""Command line: `mm report <topic>` builds a topic's charts and prints its numbers."""

import argparse
from pathlib import Path

OUT = Path("out")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mm",
                                     description="Paper market maker on Binance ticks")
    sub = parser.add_subparsers(dest="cmd", required=True)
    rep = sub.add_parser("report", help="build a topic's charts and print its numbers")
    rep.add_argument("topic")
    pap = sub.add_parser("paper", help="run the paper bot on the live stream (paper only)")
    pap.add_argument("--symbol", default="BTCUSDT")
    pap.add_argument("--minutes", type=float, default=30.0)
    pap.add_argument("--loss-limit", type=float, default=50.0,
                     help="stop a bot whose marked P&L falls below minus this (USDT)")
    args = parser.parse_args(argv)
    if args.cmd == "paper":
        return paper(args)

    from mm import plots, reports

    if args.topic not in reports.REPORTS:
        topics = ", ".join(reports.REPORTS) or "none yet"
        parser.error(f"unknown topic {args.topic!r}; topics: {topics}")
    plots.style()
    for key, value in reports.REPORTS[args.topic](OUT).items():
        print(f"{key}: {value}")
    print(f"charts -> {OUT.resolve()}")
    return 0


def paper(args) -> int:
    """Both frozen variants of the symbol (the check's pick and the least-loss one) on the live
    stream, for --minutes, then save the session under data/live/."""
    import asyncio
    import json

    from mm import backtest, live

    bt = json.loads(Path("docs/data/backtest.json").read_text())["stats"]
    fi = json.loads(Path("docs/data/fills.json").read_text())["stats"]
    if args.symbol not in bt:
        raise SystemExit(f"no frozen settings for {args.symbol}; have {', '.join(bt)}")
    if not 1 <= args.minutes <= 24 * 60 or args.loss_limit <= 0:
        raise SystemExit("--minutes must be 1 to 1440 and --loss-limit above 0")
    st, f = bt[args.symbol], fi[args.symbol]
    least = max(st["variants"], key=lambda v: st["variants"][v]["mean"])
    params = {}
    for name in dict.fromkeys([st["chosen"], least]):
        p = backtest.params(args.symbol, None, f["A"], f["k"], st["pull_level"],
                            **backtest.variants()[name])
        p.pop("tick")
        params[name] = p
    print(f"paper only: {args.symbol}, {', '.join(params)}, {args.minutes:g} min, "
          f"loss limit {args.loss_limit:g} USDT each; Ctrl-C stops early", flush=True)
    try:
        s, res = asyncio.run(live.run(args.symbol, args.minutes, params, args.loss_limit))
    except KeyboardInterrupt:
        print("stopped by hand: nothing saved")
        return 1
    if s.first_t is None or not s.steps_done:
        print("no data received")
        return 1
    out = live.save(s, res, args.symbol)
    for name, r in res.items():
        print(f"{name}: {r['pnl']:+.2f} USDT, {r['fills']} fills, ended {r['reason']}")
    print(f"saved -> {out}")
    return 0
