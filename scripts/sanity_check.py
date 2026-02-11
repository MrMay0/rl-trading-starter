from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {path.resolve()}")

    df = pd.read_csv(path)
    if "datetime" not in df.columns:
        raise ValueError("Dataset must contain a 'datetime' column.")

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"]).copy()
    df = df.sort_values("datetime")
    df = df.reset_index(drop=True)
    return df


def sanity_checks(df: pd.DataFrame) -> list[str]:
    issues: list[str] = []

    # Required columns
    required = [
        "open", "high", "low", "close", "volume",
        "ret_1h", "log_ret_1h", "vol_24h", "ret_norm",
        "is_overnight", "hour",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        issues.append(f"Missing columns: {missing}")

    # Datetime strictly increasing?
    dt = df["datetime"].diff()
    if (dt <= pd.Timedelta(0)).any():
        issues.append("Datetime is not strictly increasing (duplicates or unsorted).")

    # NaNs check (after warmup we expect minimal NaNs)
    nan_rates = df[required].isna().mean(numeric_only=False)
    high_nan = nan_rates[nan_rates > 0.01]
    if len(high_nan) > 0:
        issues.append(f"High NaN rates (>1%) in: {high_nan.to_dict()}")

    # Price validity
    if (df["close"] <= 0).any():
        issues.append("Found non-positive close prices.")
    if (df["high"] < df["low"]).any():
        issues.append("Found rows with high < low.")
    if ((df["open"] > df["high"]) | (df["open"] < df["low"])).any():
        issues.append("Found rows where open is outside [low, high].")
    if ((df["close"] > df["high"]) | (df["close"] < df["low"])).any():
        issues.append("Found rows where close is outside [low, high].")

    # Volatility sanity
    if (df["vol_24h"] < 0).any():
        issues.append("Found negative volatility (should not happen).")

    # ret_norm finite
    if (~np.isfinite(df["ret_norm"].astype(float))).any():
        issues.append("Found non-finite ret_norm values.")

    return issues


def make_report(df: pd.DataFrame) -> str:
    # Basic stats
    start = df["datetime"].min()
    end = df["datetime"].max()
    n = len(df)

    # Gap stats
    gaps = df["datetime"].diff().dropna()
    gap_counts = gaps.value_counts().head(10)

    # Overnight rate
    overnight_rate = df["is_overnight"].mean()

    # Return stats
    lr = df["log_ret_1h"].astype(float)
    vol = df["vol_24h"].astype(float)

    lines = []
    lines.append("# Sanity Check Report — NVDA dataset v0")
    lines.append("")
    lines.append(f"- rows: {n:,}")
    lines.append(f"- datetime range: {start} → {end}")
    lines.append("")
    lines.append("## Top time gaps (diff between consecutive rows)")
    lines.append(gap_counts.to_string())
    lines.append("")
    lines.append("## Overnight flag")
    lines.append(f"- is_overnight rate: {overnight_rate:.4f}")
    lines.append("")
    lines.append("## Returns / vol summary")
    lines.append(lr.describe().to_string())
    lines.append("")
    lines.append("vol_24h summary:")
    lines.append(vol.describe().to_string())
    lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="data/nvda_1h_dataset.csv")
    p.add_argument("--report", type=str, default="outputs/sanity_report.md")
    args = p.parse_args()

    ds_path = Path(args.dataset)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_dataset(ds_path)
    issues = sanity_checks(df)

    report = make_report(df)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Wrote report: {report_path}")
    if issues:
        print("\nISSUES FOUND:")
        for it in issues:
            print(f"- {it}")
        raise SystemExit(1)
    else:
        print("All sanity checks passed ✅")


if __name__ == "__main__":
    main()