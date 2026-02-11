from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


RAW_COLS_MAP = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    # Yahoo/yfinance sometimes has capitalized columns:
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Volume": "volume",
    "Adj Close": "close",  # if present (we prefer adjusted close if provided)
}


def load_raw_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {path.resolve()}")

    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, errors="coerce", utc=True)

    # Convert to timezone-naive UTC (simplifies downstream handling)
    df.index = df.index.tz_convert("UTC").tz_localize(None)

    # Ensure DatetimeIndex
    df.index = pd.DatetimeIndex(df.index)

    # Drop rows where datetime couldn't be parsed
    df = df[~df.index.isna()].copy()

    # Standardize columns
    df = df.rename(columns={c: RAW_COLS_MAP.get(c, c) for c in df.columns})

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Raw CSV missing columns: {missing}. Found: {list(df.columns)}")

    # Ensure numeric
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Sort + de-duplicate timestamps (keep last)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # Drop NaNs in OHLCV
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])

    # Basic validity: prices > 0
    df = df[(df["close"] > 0) & (df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0)]

    return df


def add_features_v0(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Returns
    out["ret_1h"] = out["close"].pct_change()
    out["log_ret_1h"] = np.log(out["close"]).diff()

    # Overnight flag: gaps > 2 hours
    dt = out.index.to_series().diff()
    out["is_overnight"] = (dt > pd.Timedelta(hours=2)).fillna(False)

    # Hour-of-day (from timestamp)
    out["hour"] = out.index.hour.astype(int)

    # Rolling volatility (24 bars ~ 1 day of hourly bars; includes extended hours too)
    out["vol_24h"] = out["log_ret_1h"].rolling(window=24, min_periods=24).std()

    # Normalized return (handle division safely)
    out["ret_norm"] = out["log_ret_1h"] / out["vol_24h"]
    out["ret_norm"] = out["ret_norm"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return out


def write_dataset(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Make datetime explicit as first column (easy CSV portability)
    df_to_save = df.copy()
    df_to_save.insert(0, "datetime", df_to_save.index.astype(str))

    df_to_save.to_csv(out_path, index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=str, default="data/nvda_1h_raw.csv", help="Path to raw CSV")
    p.add_argument("--out", type=str, default="data/nvda_1h_dataset.csv", help="Path to output dataset CSV")
    args = p.parse_args()

    raw_path = Path(args.raw)
    out_path = Path(args.out)

    df_raw = load_raw_csv(raw_path)
    df_feat = add_features_v0(df_raw)

    # Drop initial warmup rows where vol_24h is NaN if you want a fully usable dataset
    # (Keep them if you prefer exact alignment; for RL it's usually cleaner to drop warmup)
    df_feat = df_feat.dropna(subset=["vol_24h"]).copy()

    write_dataset(df_feat, out_path)

    print(f"Saved dataset: {out_path} | rows={len(df_feat):,} | from={df_feat.index.min()} to={df_feat.index.max()}")
    print("Columns:", list(df_feat.columns))


if __name__ == "__main__":
    main()