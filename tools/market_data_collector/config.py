"""
config.py — Reusable Crypto Market Data & News Collector (Tool 0)
------------------------------------------------------------------
100% FREE open-source sources (NO API keys required):
  1. Binance Futures USD-M Public Archive (data.binance.vision)
  2. Alternative.me Fear & Greed Index (daily macro sentiment, full history)
  3. Open-source Crypto RSS News feeds (CoinDesk, Cointelegraph, Decrypt, CryptoSlate)
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_tmp"
OUT_DIR = BASE_DIR / "processed_parquet"

# Public Hugging Face Dataset repo (open-source data -> 6.9 TB public storage!)
HF_DATASET_REPO = "Fahad1806/crypto-market-data"

# Top 4 liquid crypto pairs (CLI se koi bhi coins add kar sakte ho: --symbols XRPUSDT DOGEUSDT)
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]

# Scalping (1m, 5m) -> Intraday/Swing (15m, 1h, 4h) -> Long-term Investing (1d)
TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]

# Maximum available history (jo month coin ke liye mojood na ho wo auto-skip ho jata hai)
START_MONTH = "2020-01"
END_MONTH = "2026-11"

# Binance Futures USD-M public archive base URL
BINANCE_VISION_BASE = "https://data.binance.vision/data/futures/um/monthly"

# Free public Crypto News RSS feeds (no API key needed)
NEWS_RSS_FEEDS = {
    "coindesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "cointelegraph": "https://cointelegraph.com/rss",
    "decrypt": "https://decrypt.co/feed",
    "cryptoslate": "https://cryptoslate.com/feed/",
}
