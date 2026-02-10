from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd
import yfinance as yf
import sys


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "close",  
        "Volume": "volume",
    })

    df = df.dropna()
    df = df.sort_index()
    return df


def download_ohlcv(
    ticker: str,
    interval: str,
    start: str | None,
    end: str | None,
    period: str | None,
    auto_adjust: bool,
) -> pd.DataFrame:

    # Attempt 1: download()
    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        period=period,
        interval=interval,
        auto_adjust=auto_adjust,
        progress=False,
        threads=False,
    )
    df = _standardize(df)
    if df is not None and not df.empty:
        return df

    # Attempt 2: history()
    t = yf.Ticker(ticker)
    df = t.history(
        start=start,
        end=end,
        period=period,
        interval=interval,
        auto_adjust=auto_adjust,
    )
    df = _standardize(df)
    if df is not None and not df.empty:
        return df

    # Attempt 3: for intraday, try common Yahoo limit window if user didn't provide period
    if interval != "1d" and period is None:
        df = t.history(
            period="730d",
            interval=interval,
            auto_adjust=auto_adjust,
        )
        df = _standardize(df)

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", type=str, default="NVDA")
    parser.add_argument("--interval", type=str, default="1h", help="Bar interval: 1h, 1d, 5m, ...")
    parser.add_argument("--period", type=str, default=None, help="Yahoo period like 730d, 60d, 1y (optional)")
    parser.add_argument("--start", type=str, default="2024-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", type=str, default=None, help="End date YYYY-MM-DD (optional)")
    parser.add_argument("--out", type=str, default="data/nvda_1h.csv", help="Output CSV path")
    parser.add_argument("--auto-adjust", action="store_true", help="Use auto_adjust=True")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Python executable: {sys.executable}")
    print(f"yfinance version: {yf.__version__}")

    df = download_ohlcv(
        ticker=args.ticker,
        interval=args.interval,
        start=args.start,
        end=args.end,
        period=args.period,
        auto_adjust=args.auto_adjust,
    )

    if df is None or df.empty:
        raise RuntimeError(
            "Downloaded dataframe is empty.\n"
            "This usually means Yahoo intraday endpoints are throttled/blocked on your network.\n\n"
            "Try one of these:\n"
            "1) Switch to daily bars (recommended for Project 1):\n"
            "   python scripts/download_data.py --ticker NVDA --interval 1d --start 2022-01-01 --out data/nvda_1d.csv --auto-adjust\n"
            "2) For intraday, rely on period window (often works):\n"
            "   python scripts/download_data.py --ticker NVDA --interval 1h --period 730d --out data/nvda_1h.csv --auto-adjust\n"
            "3) Change network / disable VPN / adblock.\n"
        )

    df.to_csv(out_path)

    print(f"Saved: {out_path} | interval={args.interval} | rows={len(df):,} | from={df.index.min()} to={df.index.max()}")
    print(df.head())


if __name__ == "__main__":
    main()