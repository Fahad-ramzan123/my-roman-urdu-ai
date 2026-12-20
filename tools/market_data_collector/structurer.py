"""
structurer.py — Reusable Crypto Market + Order-Flow + Sentiment + News Structurer
---------------------------------------------------------------------------------
Usage examples:
  python structurer.py
  python structurer.py --symbols BTCUSDT ETHUSDT --timeframes 1m 5m 15m 1h 4h 1d
  python structurer.py --symbols XRPUSDT DOGEUSDT --start 2022-01 --end 2026-11
  python structurer.py --skip-existing
"""

import argparse
import json
import numpy as np
import pandas as pd

from config import END_MONTH, OUT_DIR, START_MONTH, SYMBOLS, TIMEFRAMES
from binance_fetcher import fetch_funding_rates, fetch_klines
from news_fetcher import fetch_fear_and_greed, fetch_rss_news


def structure_klines(
    klines: pd.DataFrame,
    funding: pd.DataFrame | None = None,
    fng: pd.DataFrame | None = None,
) -> pd.DataFrame:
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

    # Merge funding rate (as-of backward — no future leakage!)
    if funding is not None and not funding.empty:
        f = funding[["funding_time_ms", "funding_rate"]].sort_values("funding_time_ms").copy()
        df = pd.merge_asof(
            df.sort_values("open_time"),
            f,
            left_on="open_time",
            right_on="funding_time_ms",
            direction="backward",
        ).drop(columns=["funding_time_ms"])
    else:
        df["funding_rate"] = np.nan

    # Merge daily Fear & Greed Index (as-of backward — no future leakage!)
    if fng is not None and not fng.empty:
        g = fng[["timestamp", "fng_value"]].sort_values("timestamp").copy()
        g["fng_time_ms"] = (g["timestamp"].astype("int64") // 10**6)
        df = pd.merge_asof(
            df.sort_values("open_time"),
            g[["fng_time_ms", "fng_value"]],
            left_on="open_time",
            right_on="fng_time_ms",
            direction="backward",
        ).drop(columns=["fng_time_ms"])
    else:
        df["fng_value"] = np.nan

    keep_cols = [
        "timestamp", "open_time", "open", "high", "low", "close",
        "volume", "quote_volume", "num_trades",
        "buy_vol", "sell_vol", "delta", "buy_ratio", "cvd",
        "range_pct", "body_pct", "upper_wick_ratio", "lower_wick_ratio",
        "vol_sma_20", "vol_spike_ratio", "funding_rate", "fng_value",
    ]
    return df[keep_cols].reset_index(drop=True)


def run_collection(symbols, timeframes, start_month, end_month, skip_existing=False, skip_news=False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": "Binance Futures USD-M (data.binance.vision) + Alternative.me FnG + Public Crypto RSS",
        "symbols": symbols,
        "timeframes": timeframes,
        "start_month": start_month,
        "end_month": end_month,
        "files": [],
    }

    # 1) Sentiment & News
    fng = pd.DataFrame()
    if not skip_news:
        print("=" * 68)
        print("[*] Fetching Macro Sentiment (Fear & Greed) + Open-Source RSS News")
        print("=" * 68)
        fng = fetch_fear_and_greed()
        if not fng.empty:
            p = OUT_DIR / "fear_greed_index.parquet"
            fng.to_parquet(p, index=False, compression="snappy")
            print(f"  [SAVED] {p.name} | {len(fng):,} rows")

        news = fetch_rss_news()
        if not news.empty:
            p = OUT_DIR / "crypto_news.parquet"
            news.to_parquet(p, index=False, compression="snappy")
            print(f"  [SAVED] {p.name} | {len(news):,} articles")

    # 2) Market Data per symbol & timeframe
    total_mb = 0.0
    for sym in symbols:
        print("\n" + "=" * 68)
        print(f"[*] Collecting {sym} ({start_month} -> {end_month})")
        print("=" * 68)
        funding = fetch_funding_rates(sym, start_month, end_month)

        for tf in timeframes:
            out_path = OUT_DIR / f"{sym}_{tf}.parquet"
            if skip_existing and out_path.exists():
                print(f"  [SKIP] {out_path.name} already exists.")
                continue
            print(f"\n--- {sym} | {tf} ---")
            raw_klines = fetch_klines(sym, tf, start_month, end_month)
            if raw_klines.empty:
                print(f"  [SKIP] No data for {sym} {tf}")
                continue
            df = structure_klines(raw_klines, funding, fng)
            df.to_parquet(out_path, index=False, compression="snappy")
            size_mb = out_path.stat().st_size / (1024 * 1024)
            total_mb += size_mb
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

    summary["total_market_size_mb"] = round(total_mb, 2)
    summary_path = OUT_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + "=" * 68)
    print(f"[SUCCESS] Structured dataset ready at: {OUT_DIR} ({total_mb:.2f} MB)")
    print("=" * 68)


def main():
    parser = argparse.ArgumentParser(description="Reusable Crypto Data + Order-Flow + News Collector")
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS, help="Coins list, e.g. BTCUSDT ETHUSDT")
    parser.add_argument("--timeframes", nargs="+", default=TIMEFRAMES, help="Timeframes, e.g. 1m 5m 15m 1h 4h 1d")
    parser.add_argument("--start", default=START_MONTH, help="Start month YYYY-MM")
    parser.add_argument("--end", default=END_MONTH, help="End month YYYY-MM")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already generated parquet files")
    parser.add_argument("--skip-news", action="store_true", help="Skip Fear & Greed and RSS news fetch")
    args = parser.parse_args()
    run_collection(args.symbols, args.timeframes, args.start, args.end, args.skip_existing, args.skip_news)


if __name__ == "__main__":
    main()
