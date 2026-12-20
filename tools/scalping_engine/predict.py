"""
predict.py — Clean JSON API for Roman Urdu AI Brain to call Tool 1 (Scalping Engine)
-------------------------------------------------------------------------------------
Usage:
  python predict.py --symbol BTCUSDT --tf 5m
  python predict.py --symbol ETHUSDT --tf 1m --parquet path/to/ETHUSDT_1m.parquet
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from features import build_features

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
HF_DATASET_REPO = "Fahad1806/crypto-market-data"


def predict_latest(symbol: str, tf: str, parquet_path: str | None = None) -> dict:
    model_path = MODELS_DIR / f"scalp_{symbol}_{tf}.joblib"
    if not model_path.exists():
        return {"error": f"Model nahi mila: {model_path.name}. Pehle train.py chalayein."}

    bundle = joblib.load(model_path)
    model = bundle["model"]
    feat_cols = bundle["feature_cols"]

    if parquet_path:
        raw_df = pd.read_parquet(parquet_path)
    else:
        fname = f"{symbol}_{tf}.parquet"
        p = hf_hub_download(repo_id=HF_DATASET_REPO, filename=fname, repo_type="dataset")
        raw_df = pd.read_parquet(p)

    # Last 120 candles kaafi hain rolling features ke liye
    tail = raw_df.tail(120).reset_index(drop=True)
    feat_df = build_features(tail)
    last_row = feat_df.iloc[[-1]]

    probs = model.predict_proba(last_row[feat_cols])[0]
    p_short, p_chop, p_long = float(probs[0]), float(probs[1]), float(probs[2])

    if p_long >= p_short and p_long >= p_chop:
        signal, conf = "LONG", p_long
    elif p_short >= p_long and p_short >= p_chop:
        signal, conf = "SHORT", p_short
    else:
        signal, conf = "NO_TRADE_CHOP", p_chop

    return {
        "tool": "scalping_engine",
        "symbol": symbol,
        "timeframe": tf,
        "timestamp": str(last_row["timestamp"].iloc[0]),
        "close": round(float(last_row["close"].iloc[0]), 4),
        "signal": signal,
        "confidence": round(conf, 4),
        "probabilities": {
            "short": round(p_short, 4),
            "chop": round(p_chop, 4),
            "long": round(p_long, 4),
        },
        "context": {
            "buy_ratio": round(float(last_row["buy_ratio"].iloc[0]), 4),
            "vol_spike_ratio": round(float(last_row["vol_spike_ratio"].iloc[0]), 3),
            "upper_wick_ratio": round(float(last_row["upper_wick_ratio"].iloc[0]), 3),
            "lower_wick_ratio": round(float(last_row["lower_wick_ratio"].iloc[0]), 3),
            "swept_high_20": int(last_row["swept_high_20"].iloc[0]),
            "swept_low_20": int(last_row["swept_low_20"].iloc[0]),
            "funding_rate": float(last_row["funding_rate"].iloc[0]),
            "fng_value": float(last_row["fng_value"].iloc[0]),
        },
        "targets": {
            "horizon_candles": bundle["horizon"],
            "tp_pct": round(bundle["tp_pct"] * 100.0, 3),
            "sl_pct": round(bundle["sl_pct"] * 100.0, 3),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--tf", default="5m")
    parser.add_argument("--parquet", default=None)
    args = parser.parse_args()
    print(json.dumps(predict_latest(args.symbol, args.tf, args.parquet), indent=2))


if __name__ == "__main__":
    main()
