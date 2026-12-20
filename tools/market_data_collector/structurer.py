"""
structurer.py
-------------
Raw Binance Futures klines + funding rates ko saaf aur structured Parquet format
me badalta hai, aur har tool ke kaam aane wale Order-Flow / Trap features add karta hai:
  - buy_vol, sell_vol, delta, buy_ratio, cvd
  - range_pct, body_pct, upper_wick_ratio, lower_wick_ratio
  - vol_sma_20, vol_spike_ratio
  - funding_rate (as-of merged)
"""

import json
import numpy as np
import pandas as pd

from config import END_MONTH, OUT_DIR, START_MONTH, SYMBOLS, TIMEFRAMES
from binance_fetcher import fetch_funding_rates, fetch_klines


def structure_klines(klines: pd.DataFrame, funding: pd.DataFrame | None = None) -> pd.DataFrame:
    df = klines.copy()
    numeric_cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "quote_volume", "num_trades", "taker_buy_base_vol", "taker_buy_quote_vol",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["open_time", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)

    # Order-flow features (buyer vs seller aggressor!)
    df["buy_vol"] = df["taker_buy_base_vol"].clip(lower=0.0)
    df["sell_vol"] = (df["volume"] - df["buy_vol"]).clip(lower=0.0)
    df["delta"] = df["buy_vol"] - df["sell_vol"]
    df["buy_ratio"] = np.where(df["volume"] > 0, df["buy_vol"] / df["volume"], 0.5)
    df["cvd"] = df["delta"].cumsum()

    # Candle geometry & trap/sweep signals
    candle_range = (df["high"] - df["low"]).replace(0, np.nan)
    body = (df["close"] - df["open"]).abs()
    upper_wick = df["high"] - np.maximum(df["open"], df["close"])
    lower_wick = np.minimum(df["open"], df["close"]) - df["low"]

    df["range_pct"] = (df["high"] - df["low"]) / df["open"].replace(0, np.nan) * 100.0
    df["body_pct"] = body / df["open"].replace(0, np.nan) * 100.0
    df["upper_wick_ratio"] = (upper_wick / candle_range).fillna(0.0)
    df["lower_wick_ratio"] = (lower_wick / candle_range).fillna(0.0)

    # Volume spike
    df["vol_sma_20"] = df["volume"].rolling(20, min_periods=1).mean()
    df["vol_spike_ratio"] = np.where(df["vol_sma_20"] > 0, df["volume"] / df["vol_sma_20"], 1.0)

    # Merge funding rate (har candle par us waqt ka latest funding rate)
    if funding is not None and not funding.empty:
        f = funding[["funding_time_ms", "funding_rate"]].sort_values("funding_time_ms").copy()
        df = pd.merge_asof(
            df.sort_values("open_time"),
            f,
            left_on="open_time",
            right_on="funding_time_ms",
            direction="backward",
        )
        df = df.drop(columns=["funding_time_ms"])
    else:
        df["funding_rate"] = np.nan

    keep_cols = [
        "timestamp", "open_time", "open", "high", "low", "close",
        "volume", "quote_volume", "num_trades",
        "buy_vol", "sell_vol", "delta", "buy_ratio", "cvd",
        "range_pct", "body_pct", "upper_wick_ratio", "lower_wick_ratio",
        "vol_sma_20", "vol_spike_ratio", "funding_rate",
    ]
    return df[keep_cols].reset_index(drop=True)


def run_collection():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": "Binance Futures USD-M Public Archive (data.binance.vision)",
        "start_month": START_MONTH,
        "end_month": END_MONTH,
        "files": [],
    }

    for sym in SYMBOLS:
        print("=" * 68)
        print(f"[*] Collecting {sym} ({START_MONTH} -> {END_MONTH})")
        print("=" * 68)
        funding = fetch_funding_rates(sym, START_MONTH, END_MONTH)

        for tf in TIMEFRAMES:
            print(f"\n--- {sym} | {tf} ---")
            raw_klines = fetch_klines(sym, tf, START_MONTH, END_MONTH)
            if raw_klines.empty:
                print(f"  [SKIP] No data for {sym} {tf}")
                continue
            df = structure_klines(raw_klines, funding)
            out_path = OUT_DIR / f"{sym}_{tf}.parquet"
            df.to_parquet(out_path, index=False, compression="snappy")
            size_mb = out_path.stat().st_size / (1024 * 1024)
            print(f"  [SAVED] {out_path.name} | {len(df):,} rows | {size_mb:.2f} MB")
            summary["files"].append(
                {
                    "symbol": sym,
                    "timeframe": tf,
                    "file": out_path.name,
                    "rows": int(len(df)),
                    "size_mb": round(size_mb, 3),
                    "start_utc": str(df["timestamp"].iloc[0]),
                    "end_utc": str(df["timestamp"].iloc[-1]),
                }
            )

    summary_path = OUT_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + "=" * 68)
    print(f"[SUCCESS] Structured dataset ready at: {OUT_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    run_collection()
