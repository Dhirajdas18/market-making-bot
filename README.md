# Market Making Bot

[![CI](https://github.com/Dhirajdas18/market-making-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhirajdas18/market-making-bot/actions/workflows/ci.yml)
[![Dashboard](https://github.com/Dhirajdas18/market-making-bot/actions/workflows/pages.yml/badge.svg)](https://dhirajdas18.github.io/market-making-bot/)

A paper-only market maker built on real Binance USD-M futures ticks: what a quote faces (spread, fills, adverse
selection), Avellaneda–Stoikov quoting with a fill model scored against reality, a live paper bot, and what a
trade really costs, carried over to a daily NSE stock model. (Binance public tick files, kept locally; only
derived results are committed. The code never places an order.)

**Live lab: [dhirajdas18.github.io/market-making-bot](https://dhirajdas18.github.io/market-making-bot/)**

## Features

- [ ] Tick data and microstructure: spreads, trade signs, adverse selection
- [ ] Avellaneda–Stoikov quoting from scratch, checked on a simulated market
- [ ] A fill model with queue position, scored on real ticks
- [ ] The backtest with dated fees and funding, and its once-only check
- [ ] A live paper bot on the exchange stream
- [ ] Trading costs from daily bars, scored against true spreads
- [ ] What a trade costs the reference model

## Findings

## Quick start

```bash
uv sync
uv run mm report micro   # downloads the sample days into MM_DATA_DIR (default data/binance)
uv run python scripts/build_site.py  # site/index.html from docs/data
uv run pytest
```

## Design

- `src/mm/binance.py`: downloads Binance daily files with checksum checks, stores parquet, reads quotes and
  trades.
- Data: Binance USD-M futures public files (data.binance.vision), local only.

Research only, not investment advice. MIT licence.
