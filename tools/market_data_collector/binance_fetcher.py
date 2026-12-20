"""
binance_fetcher.py
------------------
Binance Vision public archive (data.binance.vision) se monthly:
1. USD-M Futures Klines (OHLCV + num_trades + taker_buy_base_vol + taker_buy_quote_vol)
2. Funding Rate history
download karke pandas DataFrame return karta hai (kisi API key ki zaroorat nahi).
"""

import io
import zipfile
from datetime import datetime
from pathlib import Path
import pandas as pd
import requests

from config import BINANCE_VISION_BASE, RAW_DIR

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "num_trades",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
    "ignore",
]


def iter_months(start_ym: str, end_ym: str) -> list[str]:
    start = datetime.strptime(start_ym, "%Y-%m")
    end = datetime.strptime(end_ym, "%Y-%m")
    out = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _download_zip_csv(url: str, timeout: int = 30) -> pd.DataFrame | None:
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                return None
            with zf.open(csv_names[0]) as f:
                first_line = f.readline().decode("utf-8", errors="ignore")
                f.seek(0)
                has_header = any(ch.isalpha() for ch in first_line.split(",")[0])
                return pd.read_csv(f, header=0 if has_header else None)
    except Exception as e:
        print(f"  [WARN] Skip {url}: {e}")
        return None


def fetch_klines(symbol: str, interval: str, start_ym: str, end_ym: str) -> pd.DataFrame:
    frames = []
    for ym in iter_months(start_ym, end_ym):
        fname = f"{symbol}-{interval}-{ym}.zip"
        url = f"{BINANCE_VISION_BASE}/klines/{symbol}/{interval}/{fname}"
        df = _download_zip_csv(url)
        if df is None or df.empty:
            print(f"  [MISS] {fname}")
            continue
        df = df.iloc[:, : len(KLINE_COLUMNS)].copy()
        df.columns = KLINE_COLUMNS
        frames.append(df)
        print(f"  [OK]   {fname} ({len(df):,} rows)")
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out


def fetch_funding_rates(symbol: str, start_ym: str, end_ym: str) -> pd.DataFrame:
    frames = []
    for ym in iter_months(start_ym, end_ym):
        fname = f"{symbol}-fundingRate-{ym}.zip"
        url = f"{BINANCE_VISION_BASE}/fundingRate/{symbol}/{fname}"
        df = _download_zip_csv(url)
        if df is None or df.empty:
            continue
        frames.append(df)
        print(f"  [OK]   {fname} ({len(df):,} rows)")
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    # Normalize column names
    out.columns = [c.strip().lower() for c in out.columns]
    time_col = "calc_time" if "calc_time" in out.columns else out.columns[0]
    rate_col = "last_funding_rate" if "last_funding_rate" in out.columns else out.columns[-1]
    res = pd.DataFrame(
        {
            "funding_time_ms": pd.to_numeric(out[time_col], errors="coerce"),
            "funding_rate": pd.to_numeric(out[rate_col], errors="coerce"),
        }
    ).dropna()
    return res.sort_values("funding_time_ms").drop_duplicates("funding_time_ms").reset_index(drop=True)
