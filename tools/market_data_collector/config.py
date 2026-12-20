"""
config.py — Crypto Market Data Collector (Tool 0)
--------------------------------------------------
100% FREE public Binance Vision archives (data.binance.vision) use karta hai.
Kisi API key ya secret ki zaroorat nahi!
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_tmp"
OUT_DIR = BASE_DIR / "processed_parquet"

# Public Hugging Face Dataset repo (open-source market data — koi secret nahi!)
HF_DATASET_REPO = "Fahad1806/crypto-market-data"

# Coins to collect
SYMBOLS = ["BTCUSDT", "ETHUSDT"]

# Timeframes (Binance Futures USD-M klines)
TIMEFRAMES = ["5m", "15m", "1h"]

# Months to download (YYYY-MM format) — shuru me 12 mahine ka clean history
START_MONTH = "2025-11"
END_MONTH = "2026-10"

# Binance Futures USD-M public archive base URL
BINANCE_VISION_BASE = "https://data.binance.vision/data/futures/um/monthly"
