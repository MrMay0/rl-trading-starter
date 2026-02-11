# Dataset v0 — NVDA 1h (Project 1)

## Source
Yahoo Finance via `yfinance`.

## Asset
- Ticker: NVDA

## Frequency & period
- Bars: 1 hour (1h)
- Start: 2023-03-15
- End: 2026-02-09

## Files (local, not committed)
- `data/nvda_1h_raw.csv`: raw OHLCV as downloaded
- `data/nvda_1h_dataset.csv`: cleaned + features (v0)

## Cleaning rules (v0)
- Datetime index parsed and sorted
- Drop rows with NaN in OHLCV
- Keep rows with `volume >= 0` (volume can be 0 for some extended hours)
- Remove duplicate timestamps (keep last)

## Features (v0)
Price:
- `ret_1h`: simple return of `close`
- `log_ret_1h`: log return of `close`

Risk:
- `vol_24h`: rolling std of `log_ret_1h` over 24 bars
- `ret_norm`: `log_ret_1h / vol_24h` (0 where vol is missing)

Session/time:
- `is_overnight`: True if the time gap from previous bar > 2 hours
- `hour`: hour-of-day in exchange timezone (or local dataset timezone)

## Notes
- No fees, no explicit spread, no market impact in v0.
- Intraday endpoints can be unstable; daily fallback exists if needed.