# Pre-registration: the market-making check

Written and pushed on 2026-11-29, **before any check-zone day was read**. The code is at commit `b8e4905`, and the
fit-zone results are in `docs/data/backtest.json`. The check runs once (`mm report check`), writes
`runs/check.json` and refuses to run again.

## What is frozen (from the fit zone, 48 days 2023-05-19 to 2023-12-28)
- **Strategy:** GLFT closed-form quotes on a one-second clock with:
  - inventory capped at ±10 orders of 100 USDT;
  - an EWMA volatility with a 300 s half-life and a 300 s warm-up;
  - post-only rounding to the day's tick;
  - a taker flatten at the day's end.
- **Fills:** pessimistic (a trade strictly through the quote). Latency 250 ms.
- **Fees:** maker 0.02%, taker 0.05% (VIP 0; third-party sources, as the official dated page is not
  machine-readable). Funding comes from Binance's fundingRate files.
- **Fill intensity (topic 3 fit):** BTCUSDT A 0.0706/s, k 0.7397/bp; ETHUSDT 0.0782, 0.7693; TRBUSDT 0.0726, 0.1944.
- **Quote-pull level** (95th percentile of 60 s realised vol, fit zone): BTCUSDT 8.875 bp, ETHUSDT 9.259 bp, TRBUSDT
  33.743 bp.
- **Variant per symbol,** chosen by the rule fixed in the design (highest daily Sharpe of 12, the luck gate's
  pick):
  - BTCUSDT g0.01-micro-all;
  - ETHUSDT g0.01-micro-all;
  - TRBUSDT g0.01-mid-all.

  All 12 lose on the fit zone, and the gate fails for all three symbols.

## Check days
These are 30 seeded days (10 a month, seed 20261131) in 2024-01-01 → 2024-03-30, the last day with bookTicker files:
2024-01-02, 01-16, 01-18, 01-20, 01-21, 01-22, 01-24, 01-25, 01-26, 01-28, 02-06, 02-08, 02-10, 02-11, 02-13,
02-17, 02-19, 02-21, 02-24, 02-29, 03-01, 03-05, 03-06, 03-07, 03-08, 03-12, 03-16, 03-19, 03-24, 03-25.

## Pass rule (deciding: BTCUSDT and ETHUSDT, each separately)
The mean daily P&L after fees and funding must be above 0 under pessimistic fills, **and** the one-sided
moving-block bootstrap p must be below 0.05:
- blocks of 5 days;
- 10,000 draws;
- seed 20261131;
- p = the share of resampled means of the centred series that reach the observed mean.

## Reported beside, deciding nothing
- TRBUSDT on the same rule.
- For each symbol:
  - maker fee 0;
  - optimistic fills;
  - the variant with the smallest fit-zone loss (BTCUSDT and ETHUSDT g1-micro-pull, TRBUSDT g1-mid-pull).

If the run crashes before printing anything, the code may be fixed and run again, with the fix committed and
noted here.

## Note after the run (review, 2026-11-29)
- The run did not crash; `runs/check.json` is the only run.
- **The pick ranks 11th of 12 by fit-zone mean** on all three symbols. With every variant losing, the
  highest Sharpe favours the most variable loser. The rule was applied as written, and the smallest-loss
  variant is reported beside it.
- **Fills were compared as floats.** A quote computed as k·tick can sit one float step above the parsed
  trade price, so a trade exactly at our bid counted as through it. The code now compares whole ticks.
  On the fit-zone days the pick moves by under 0.6 USDT a day (`mm report tickfix`). The check is not
  recomputed.
