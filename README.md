# Market Making Bot

[![CI](https://github.com/Dhirajdas18/market-making-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhirajdas18/market-making-bot/actions/workflows/ci.yml)
[![Dashboard](https://github.com/Dhirajdas18/market-making-bot/actions/workflows/pages.yml/badge.svg)](https://dhirajdas18.github.io/market-making-bot/)

A paper-only market maker built on real Binance USD-M futures ticks: what a quote faces (spread, fills, adverse
selection), Avellaneda–Stoikov quoting with a fill model scored against reality, a live paper bot, and what a
trade really costs, carried over to a daily NSE stock model. (Binance public tick files, kept locally; only
derived results are committed. The code never places an order.)

**Live lab: [dhirajdas18.github.io/market-making-bot](https://dhirajdas18.github.io/market-making-bot/)**, run
the quoting simulator with your own settings and explore the tick-data measurements.

## Features

- [x] Tick data and microstructure: spreads, trade signs, adverse selection
- [x] Avellaneda–Stoikov quoting from scratch, checked on a simulated market
- [x] A fill model with queue position, scored on real ticks
- [x] The backtest with dated fees and funding, and its once-only check
- [x] A live paper bot on the exchange stream
- [x] Trading costs from daily bars, scored against true spreads
- [x] What a trade costs the reference model

## Findings

### 1. A fill at the best price loses money before fees

<table><tr>
<td><a href="docs/img/decomposition.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/decomposition.png"><img src="docs/img/decomposition.gif" alt="Spread earned at the best price against the mid move in 60 seconds, per symbol"></picture></a></td>
<td><a href="docs/img/impact.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/impact.png"><img src="docs/img/impact.gif" alt="Mid move after a trade by horizon, smallest and largest orders, per symbol"></picture></a></td>
</tr></table>

Every best bid/ask change and every trade on 16 seeded days of 2023 (two a month, 19 May to 17 Dec) for
BTCUSDT, ETHUSDT and TRBUSDT perpetuals. TRBUSDT was picked by a rule fixed before any strategy work: the
widest spread in basis points among the 30 most-traded others (a first rule, quote at 2+ ticks, fitted none
of the 27 with data). Each taker order is set against the last quote stamped before it; the mid
1, 10 and 60 seconds later shows how much of the spread a maker keeps.

- **The spread is one tick:** BTCUSDT quotes 0.1 apart 99.6% of the time (0.037 bp), ETHUSDT 99.7%
  (0.056 bp), TRBUSDT 86.4% (4.18 bp).
- **The move outweighs it:** a maker filled at the best price earns 0.015 bp on BTCUSDT and 0.061 bp on
  ETHUSDT, then sees the mid move 1.40 bp against it within 60 s. On TRBUSDT it earns 1.61 and loses 2.51.
  Leaving out the 1–2% of orders in a millisecond where both sides traded (their quote may be stale)
  changes these by under 0.3 bp.
- **Big orders are the problem:** BTCUSDT orders of ~30 USDT barely move the mid (−0.10 bp after 60 s);
  orders of ~23,000 USDT move it 3.99 bp. Orders that walk past the best price are 12% of orders but
  52% of the money traded.
- **Fees come on top:** Binance charges makers a fee too, so a bot that quotes at the touch and waits
  starts behind; the quoting model (next) has to pick where and when to quote.

<table><tr>
<td><a href="docs/img/hourly.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/hourly.png"><img src="docs/img/hourly.gif" alt="Quoted spread by hour of day relative to its median"></picture></a></td>
<td><a href="docs/img/roll.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/roll.png"><img src="docs/img/roll.gif" alt="Roll estimate from trade prices against the true daily effective spread"></picture></a></td>
</tr></table>

- **Spreads widen in two afternoon hours:** BTCUSDT's spread is 1.30× its median at 13:00 UTC
  and 1.24× at 16:00; ETHUSDT 1.31× at 16:00. Why is not tested here.
- **Roll's estimate misses:** from trade prices alone it gives 0.12 bp for BTCUSDT against a true
  quoted 0.037 and effective 1.24 (medians of days); on these markets it tracks neither. It is fed
  every fill, so one big order stepping through price levels pulls it down.

### 2. Leaning on inventory cuts the risk; the exact model also keeps the profit

<table><tr>
<td><a href="docs/img/profit.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/profit.png"><img src="docs/img/profit.gif" alt="Profit across 10,000 simulated days for Avellaneda-Stoikov, symmetric and GLFT quoting"></picture></a></td>
<td><a href="docs/img/lean.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/lean.png"><img src="docs/img/lean.gif" alt="Bid distance below the mid against inventory for Avellaneda-Stoikov and GLFT"></picture></a></td>
</tr></table>

Avellaneda–Stoikov (2008) and Guéant–Lehalle–Fernandez-Tapia (2013, "GLFT") built from scratch and run
on the paper's simulated market: the mid takes ±σ√dt steps, a quote δ from the mid fills with
probability A·e<sup>−kδ</sup>·dt (σ 2, k 1.5, A 140, 200 steps a day). 10,000 days per setting, the same
random numbers for every strategy. GLFT is solved exactly (an eigen-decomposition) with inventory capped
at ±10; the in-browser simulator runs the same steps in JavaScript, checked against Python in CI.

- **The paper reproduces:** at risk aversion γ 0.1 the inventory strategy makes 64.8 ± 6.5 a day
  (paper 65.0 ± 6.6); quoting the same spread symmetrically makes 68.2 ± 13.3 (paper 68.4 ± 12.7).
  All six rows of the paper's three tables match.
- **The lean costs a little profit and cuts the swings:** profit ±6.5 against ±13.3, and end-of-day
  inventory ±2.9 units against ±8.4 (at γ 0.01 the cut is smaller: ±8.9 against ±13.5).
- **The approximate model overreacts:** short 4 units at half a day left, Avellaneda–Stoikov bids
  0.05 above the mid; GLFT still bids 0.46 below it.
- **At high risk aversion the gap is large:** at γ 1, Avellaneda–Stoikov widens to a 3.03 spread and
  makes 31.5 ± 4.9; exact GLFT quotes 1.21 and makes 63.9 ± 5.6 with about the same inventory swings (±1.7 against ±1.6), never holding more than
  10 units either way (Avellaneda–Stoikov has no cap).
- **The closed-form shortcut works at low risk aversion only:** at γ 0.1 GLFT's formula is within 0.8%
  of the exact bid for inventories −6 to 6; at γ 1 it is up to 30% off.

<p align="center"><a href="docs/img/path.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/path.png"><img src="docs/img/path.gif" alt="One simulated day: mid, bid and ask with inventory below"></picture></a></p>

### 3. At the best price, only the most optimistic fill count stops the losses

<p align="center"><a href="docs/img/fillrules.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/fillrules.png"><img src="docs/img/fillrules.gif" alt="Fill rate within 60 seconds and maker gain per fill, by fill rule and symbol"></picture></a></p>

Every 10 seconds of the 16 sample days, a 100 USDT order joins the back of the best bid and of the best
ask and rests at its price for 60 seconds (276,064 placements per symbol). Binance publishes no
per-order queue data, so whether it would have filled is bounded by four rules: only when a trade goes
through its price (lowest); when the queue ahead has traded first (FIFO); the same but never more queue
ahead than the book shows at that price (capped); on any trade at its price (highest). Gain is the mid
60 seconds after the fill against the fill price; per order placed, an unfilled order counts as 0, so
the truth lies between the lowest and highest rule.

- **It fills often:** 71–97% within a minute on BTCUSDT, 73–96% on ETHUSDT, 58–82% on TRBUSDT.
- **Per order placed, before fees:** BTCUSDT between −0.80 bp (trade-through) and −0.09 (any touch
  trade), ETHUSDT −0.81 to −0.17, TRBUSDT −1.13 to +0.31. The two queue rules sit near the
  pessimistic end (BTCUSDT −0.73 FIFO, −0.68 capped).
- **Fills that the price trades through lose the same under every rule:** −1.13 bp each on BTCUSDT,
  −1.11 on ETHUSDT, −1.94 on TRBUSDT. The rules differ in how many fills at our price, before any
  trade-through, they count: on BTCUSDT 27% of FIFO fills (at −0.53), 47% of capped fills (−0.62) and
  94% of touch fills (−0.03).
- **The unknown part is the queue:** the optimistic rule's extra fills are orders that may never have
  reached the front of the line, so the best case is not a plan.

<p align="center"><a href="docs/img/intensity.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/intensity.png"><img src="docs/img/intensity.gif" alt="How often trades reach each distance from the mid, observed and fitted"></picture></a></p>

The quoting models of finding 2 assume a quote δ from the mid is reached at A·e<sup>−kδ</sup> per
second. Measured on 1-second steps, then fitted on 12 days and checked on the 4 left out, four times:

- **One exponential bends the wrong way:** trades reach the nearest and the farthest distances more
  often than the fit says and the middle less often (BTCUSDT ×1.72 at 0.25 bp, ×0.72 at 3 bp, ×1.60
  at 6 bp; TRBUSDT ×2.89, ×0.67, ×2.02).
- **It carries over unevenly:** on the four left-out blocks of days the typical miss is ×1.13, ×3.48,
  ×1.19 and ×1.17 on BTCUSDT, ×1.17–×2.53 on ETHUSDT and ×1.71–×6.54 on TRBUSDT.
- **Fitted values:** BTCUSDT A 0.071 per second, k 0.740 per bp; ETHUSDT 0.078, 0.769; TRBUSDT 0.073,
  0.194.

### 4. The backtest loses after fees, and the once-only check confirms it

<table><tr>
<td><a href="docs/img/backtest_parts.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/backtest_parts.png"><img src="docs/img/backtest_parts.gif" alt="Chosen variant's daily profit split into spread, inventory moves, fees and funding"></picture></a></td>
<td><a href="docs/img/check.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/check.png"><img src="docs/img/check.gif" alt="Profit per check day in early 2024 for each symbol"></picture></a></td>
</tr></table>

GLFT quotes (finding 2) set once a second from the real Binance book, 100 USDT orders, inventory
capped at 10 orders, quotes live 250 ms after they are set, fills only when a trade goes through the
quote (the cautious rule of finding 3), VIP 0 fees (maker 0.02%, taker 0.05%; third-party figures, the
official dated fee page is not machine-readable) and funding charged, inventory sold at the end of each
day. Twelve versions (risk aversion 0.01 / 0.1 / 1, mid or microprice, quoting always or pulling in fast
markets) on 48 seeded days of 2023; the rule fixed in the design takes the highest Sharpe ratio (the
luck gate from an earlier repo). With every version losing, that is the steadiest loser: it ranked 11th of
12 by mean on all three symbols. That pick, every setting and the pass rule were [pre-registered](runs/preregistration.md) before 30
seeded days of January–March 2024 were read once.

- **All twelve versions lose on 2023 days, on every symbol:** the gate fails for all three. The pick on
  BTCUSDT loses 122.49 USDT a day: it earns +61.32 from the spread, loses −97.44 to inventory moves and
  −86.36 to fees.
- **The check fails:** BTCUSDT −295.30 USDT a day and ETHUSDT −370.16 on the 2024 days, p 1.000 for both;
  TRBUSDT (beside) −103.34.
- **Fees alone don't explain it:** with no maker fee the pick still loses 90.57 (BTCUSDT) and 114.69
  (ETHUSDT) a day on the check days; breaking even on 2023 days needed a maker rebate of 0.0084%
  (BTCUSDT), 0.0085% (ETHUSDT), 0.0135% (TRBUSDT).
- **The most cautious version loses least:** risk aversion 1 with quotes pulled in fast markets lost
  least in 2023 and loses 31.22 (BTCUSDT), 37.17 (ETHUSDT) and 2.84 (TRBUSDT) a day in 2024.
- **Latency moves the loss:** quotes live after 50 ms instead of 250 ms lose 101.59 instead of 122.49 a
  day on BTCUSDT (2023 days); after 1 s, 188.35 (one run each, no error range). The one-second decision
  clock is a limit of this backtest and was not varied.
- **A review fix after the check:** fills were compared as floats, so a trade exactly at the quote could
  count as through it. Comparing whole ticks moves the 2023 pick by under 0.6 USDT a day (BTCUSDT
  −122.49 to −122.01); the check is kept as it ran.

### 5. Live, the bot keeps losing, and its sessions replay exactly

<a href="docs/img/live.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/live.png"><img src="docs/img/live.gif" alt="Loss per hour of each live paper session beside the 2023 backtest and 2024 check rates"></picture></a>

The two variants of finding 4 (the check's pick and the least-loss one) run on Binance's free public
stream (best bid and ask, trades, mark price and funding), paper only: no account, no keys, no order
sent. They keep the backtest's rules (one decision a second, quotes live 250 ms later, cautious fills,
the same fees) in exchange time, so a saved session can be replayed offline through the backtest code.
Run on demand, one session at a time.

- **The pick loses live, as it did in testing:** −16.25 USDT an hour (BTCUSDT, 60 minutes), −18.40
  (BTCUSDT, 15 minutes) and −11.61 (ETHUSDT, 60 minutes), against −5.10 / −5.89 an hour on 2023 days
  and −12.30 / −15.42 on the 2024 check days (one session each, no error range; day rates divided by 24).
- **The least-loss variant loses little:** −0.15 and −1.13 an hour (BTCUSDT) and −1.34 (ETHUSDT), against
  −1.13 / −1.47 on 2023 days; with 9 to 42 fills a session, too few to compare the rates.
- **Sessions replay to the same result:** the ETHUSDT session and the 15-minute BTCUSDT session give
  the same profit and fill count when replayed offline.
- **A bug the first BTCUSDT hour found:** both variants differed from their replay (the pick 549 fills
  and −16.24 USDT live against 547 and −16.20; the cautious one the same 14 fills but −0.1464 against
  −0.1456, so a quote price differed too). The bot stepped once either stream was
  1 s past the window, so a trade or a book arriving late behind the other stream could be missed. It now
  waits for both streams; a test with trades 1.5 s late failed before the fix and passes after, and the
  15-minute session ran on the fixed code. Which message was late in that hour can't be told: arrival
  order wasn't saved. Sessions now count messages that arrive after their window was settled, and
  reconnects. An earlier BTCUSDT hour was lost when the stream dropped; the bot now reconnects, and stops
  as stale if either stream is silent for 5 s.
- **Arrival delay:** messages arrive about 60 ms after Binance stamps them (95th percentile 163–207 ms;
  834 ms for the book stream in the first BTCUSDT hour), clock offset included: a quarter of the
  250 ms the backtest allows before a quote is live, before any order is even sent.

### 6. Daily bars can't tell a small spread, and the size-based cost depends on the model

<table><tr>
<td><a href="docs/img/estimators.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/estimators.png"><img src="docs/img/estimators.gif" alt="Spread estimated from daily bars against the true quoted spread, three estimators, Binance symbol-months"></picture></a></td>
<td><a href="docs/img/nse.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/nse.png"><img src="docs/img/nse.gif" alt="Estimated price move from a 1 lakh and a 10 lakh rupee order by year for NSE top 200 stocks, two models"></picture></a></td>
</tr></table>

A daily-bars-only dataset (like the reference model's NSE data) can only guess its trading cost. Three
published spread estimators (Roll; Corwin–Schultz, from highs and lows; Abdi–Ranaldo, from close, high
and low) were scored on Binance, where the true spread is known: 60 symbols spread over the volume
ranks in October 2023 and February 2024 (119 symbol-months; one symbol lacks a month), the true spread
time-weighted from every quote on 6 seeded days of each month (714 days read). True spreads ran from
0.10 to 22.90 bp, median 1.93.

- **The spread estimators fail at this scale:** their rank correlation with the true spread is −0.04
  (Roll), −0.16 (Corwin–Schultz) and −0.14 (Abdi–Ranaldo), and where they are above 0 they come out 72
  to 101 times too high. Roll gives 0 in 59% of months and Abdi–Ranaldo in 68%.
- **None beats a constant guess:** mapped through a fit on the other half of the symbols (months at 0
  guessed at that half's median), their median miss is ×1.61 (Roll), ×1.71 (Corwin–Schultz) and ×1.66
  (Abdi–Ranaldo), against ×1.61 for guessing every month at the other half's median. Amihud's
  illiquidity measure does better (rank correlation 0.46, held-out miss ×1.51).
- **What they track instead:** Corwin–Schultz has a rank correlation of 0.60 with daily volatility, the
  true spread −0.07. In a simulation with a known spread and small volatility all three recover it
  (tests); here the spreads are a few bp next to far larger daily moves.
- **The price move after single orders grows slowly with size:** the mean 60 s mid move after 27
  million single aggressor orders (16 days of BTCUSDT, ETHUSDT, TRBUSDT; 14.1, 8.5 and 4.4 million)
  against order size over daily traded value has a log-log slope of 0.44, 0.17 and 0.28 (0.23
  pooled). The square-root law (0.5) describes large orders worked over hours, which these are not.
  Held at 0.5 and fitted on the largest orders (up to 1.9e−5 of daily value), its constant Y is 1.77.
- **On the NSE top 200 (27,530 stock-months, 2014–2025):** each month's top 200 by the lake's
  point-in-time rank at the previous month end, renamed symbols mapped to their current name, and 844
  stock-months with a split or other price adjustment left out. A 1 lakh rupee order moves the price a
  median 3.9 bp by the square-root law (rank 1–50: 2.0; rank 151–200: 7.0), above the reference model's
  flat 5 bp in 36% of stock-months; by the Binance slope, 1.4 bp (2%). A 10 lakh order: 12.2 bp (90%)
  against 2.4 bp (8%). Both fall over the years because median traded value rose (31 cr in 2014, 166 cr
  in 2025) and it sits in the formula. Raw Corwin–Schultz on the same stocks says 76.1 bp, which the
  Binance test says not to believe; NSE's official close is a 30-minute average, not a last trade,
  which the close-based estimators also assume away.
- **Untested transfer:** a 1 lakh order is a median 1.2e−4 of an NSE stock's daily value, beyond the
  99th percentile of the Binance orders (3.0e−5); 10 lakh (1.2e−3) is beyond their 99.99th (4.9e−4). The
  data has no NSE quotes or fills, so neither model is checked on NSE.

### 7. What changed in the reference model

The reference model (a daily NSE stock ranker traded at the next open, kept privately) charged every
order a flat 0.05% slippage. From findings 5 and 6 it now:

- **Charges each order by its size:** the larger of the flat 0.05% and the square-root estimate of
  finding 6 (Y and the inputs as printed by `mm report estimators` and `mm report nse`), using
  volatility and traded value from the days before the trade. The flat rule, the estimate alone and the
  slower crypto slope stay runnable beside it, and its walk-forward reports all four.
- **Keeps its verdict:** no version of the model passes its pre-set walk-forward bars under any of the
  four cost rules. Its figures stay with the model's private code, so none are quoted here.
- **Checks fills where they can be checked:** paper trading computes fills from the cost model, so it
  can't test it. The fill check moved to the first small real-money stage: each order's broker price
  against the open, compared with the model's prediction for that order (the live replay of finding 5
  is the crypto version of that check).
- **Says what is untested:** the cost constant comes from crypto orders; nothing in the data checks it
  on NSE stocks until real orders are placed.

## Quick start

```bash
uv sync
uv run mm report micro   # downloads the sample days into MM_DATA_DIR (default data/binance)
uv run mm report model
uv run mm report fills
uv run mm report backtest   # 48 fit days; then `check` runs once (runs/check.json), `checkview` reads it
uv run mm paper --symbol BTCUSDT --minutes 60   # paper only: no account, no keys, no orders sent
uv run mm report live       # saved sessions: results, offline replay, arrival delays
uv run mm report estimators # 60 symbols' true spreads (downloads ~10 GB, keeps one row a day)
uv run mm report nse        # needs the lake: MM_LAKE_DIR (daily NSE bars, not included)
# topics: micro, model, fills, backtest, check, checkview, live, estimators, nse
uv run python scripts/build_site.py  # site/index.html from docs/data
uv run pytest
```

## Design

- `src/mm/binance.py`: downloads Binance daily files with checksum checks, stores parquet, reads quotes and
  trades; the seeded sample days.
- `src/mm/micro.py`: quoted, effective and realised spread, the mid's move after a trade, taker orders
  rebuilt from same-millisecond fills, crossed-book cleaning, Roll's estimate.
- `src/mm/quoting.py`: Avellaneda–Stoikov reservation price and spread; GLFT exact (matrix exponential by
  scaling and squaring) and closed-form quotes.
- `src/mm/sim.py`: the simulated market (paper's procedure) with injectable random numbers; mulberry32.
- `src/mm/lab.js`, `sim-ui.js`: the same quotes and simulator in the browser (checked against Python
  in node).
- `src/mm/fills.py`: four fill rules for a resting quote (trade-through, FIFO queue, queue capped by
  the visible book, any touch trade), markouts, trade-reach rates, the A·e^(−kδ) fit, day blocks.
- `src/mm/steps.py`, `engine.py`, `backtest.py`: one row per second (book, deepest trades after the
  latency), the GLFT backtest (EWMA volatility, inventory cap, post-only, fees, funding, flatten), days,
  funding files and the twelve variants.
- `src/mm/live.py`: the paper bot on Binance's public stream (book, trades, mark price and funding),
  in exchange time so a saved session replays to the same result; reconnects on drops, stops on a stale
  stream or a loss limit.
- `src/mm/estimators.py`: Roll, Corwin–Schultz (with the overnight-gap shift), Abdi–Ranaldo and Amihud
  from daily bars; the square-root impact law.
- `src/mm/costs_xs.py`: the spread cross-section (symbols over the volume ranks, seeded days, true
  time-weighted spread), scoring with a held-out calibration, and the NSE stock-month table.
- `src/mm/gate.py`: the luck gate and deflated Sharpe ratio, ported from the deflated-Sharpe repo.
- `src/mm/symbols.py`: tick sizes from the price grid, the volume ranking and the thin-symbol rule.
- `src/mm/reports.py`, `plots.py`, `site.py`: report numbers and charts, chart style, the lab page.
- Conventions: spreads in basis points of the mid; a trade's quote is the last one stamped strictly
  before it; sizes in USDT notional; times are Binance's matching-engine times (UTC).
- Data: Binance USD-M futures public files (data.binance.vision), local only.

Research only, not investment advice. MIT licence.
