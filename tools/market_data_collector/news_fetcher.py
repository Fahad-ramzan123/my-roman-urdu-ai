"""
news_fetcher.py
---------------
100% FREE open-source Crypto Sentiment & News collector (NO API key needed):
1. Fear & Greed Index FULL daily history (api.alternative.me/fng/?limit=0)
2. Latest Crypto News from public RSS feeds (CoinDesk, Cointelegraph, Decrypt, CryptoSlate)
   - UTC timestamp + source + title + summary + link + simple detected coins
"""

import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
import pandas as pd
import requests

from config import NEWS_RSS_FEEDS

COIN_PATTERNS = {
    "BTC": r"\b(btc|bitcoin)\b",
    "ETH": r"\b(eth|ethereum|ether)\b",
    "SOL": r"\b(sol|solana)\b",
    "BNB": r"\b(bnb|binance coin)\b",
}


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text or "").strip()


def _detect_coins(text: str) -> str:
    low = (text or "").lower()
    hits = [sym for sym, pat in COIN_PATTERNS.items() if re.search(pat, low)]
    return ",".join(hits) if hits else "GENERAL"


def fetch_fear_and_greed() -> pd.DataFrame:
    url = "https://api.alternative.me/fng/?limit=0&format=json"
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        rows = r.json().get("data", [])
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(pd.to_numeric(df["timestamp"]), unit="s", utc=True)
        df["fng_value"] = pd.to_numeric(df["value"], errors="coerce")
        df["fng_label"] = df["value_classification"].astype(str)
        out = (
            df[["timestamp", "fng_value", "fng_label"]]
            .dropna()
            .drop_duplicates("timestamp")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        print(f"  [OK]   Fear & Greed Index ({len(out):,} daily rows)")
        return out
    except Exception as e:
        print(f"  [WARN] Fear & Greed fetch failed: {e}")
        return pd.DataFrame()


def fetch_rss_news() -> pd.DataFrame:
    records = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; CryptoResearchBot/1.0)"}
    for source, url in NEWS_RSS_FEEDS.items():
        try:
            r = requests.get(url, headers=headers, timeout=20)
            r.raise_for_status()
            root = ET.fromstring(r.content)
            items = root.findall(".//item")
            count = 0
            for item in items:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                desc = _strip_html(item.findtext("description") or "")[:500]
                pub_raw = (item.findtext("pubDate") or "").strip()
                try:
                    ts = parsedate_to_datetime(pub_raw)
                    ts_utc = pd.Timestamp(ts).tz_convert("UTC") if ts.tzinfo else pd.Timestamp(ts, tz="UTC")
                except Exception:
                    ts_utc = pd.NaT
                if not title:
                    continue
                records.append(
                    {
                        "timestamp": ts_utc,
                        "source": source,
                        "title": title,
                        "summary": desc,
                        "coins": _detect_coins(f"{title} {desc}"),
                        "link": link,
                    }
                )
                count += 1
            print(f"  [OK]   RSS {source} ({count} articles)")
        except Exception as e:
            print(f"  [WARN] RSS {source} failed: {e}")

    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    return df.drop_duplicates(subset=["title"]).sort_values("timestamp", ascending=False).reset_index(drop=True)
