"""
features.py — Scalping Microstructure & Order-Flow Feature Builder (Tool 1)
---------------------------------------------------------------------------
Koi hardcoded trading rules (jaise "if RSI < 30 buy") NAHI hain!
Sirf raw market measurements (returns, delta, CVD, wick geometry, liquidity sweep
distances, volatility, funding, FnG, time-of-day) nikalta hai taake ML model
KHUD profitable patterns aur traps data se seekh sake.
"""

import numpy as np
import pandas as pd

FEATURE_COLS = [
    # Multi-horizon returns
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_20",
    # Order-flow (buy vs sell pressure)
    "buy_ratio", "delta_norm", "delta_sum_5_norm", "delta_sum_20_norm",
    "cvd_slope_5", "cvd_slope_20", "vol_spike_ratio", "trades_per_vol",
    # Candle geometry & trap signals
    "range_pct", "body_pct", "body_dir", "upper_wick_ratio", "lower_wick_ratio",
    # Rolling structure / liquidity sweep context
    "dist_high_20", "dist_low_20", "dist_high_50", "dist_low_50",
    "swept_high_20", "swept_low_20",
    # Volatility regime
    "atr_pct_14", "vol_regime_ratio", "ema_dist_20", "ema_dist_50",
    # Macro / Futures sentiment
    "funding_rate", "fng_value",
    # Cyclical time-of-day (London/NY/Asia session patterns khud seekhe)
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("open_time").reset_index(drop=True).copy()

    close = out["close"].replace(0, np.nan)
    vol = out["volume"].replace(0, np.nan)

    # Returns
    for h in (1, 3, 5, 10, 20):
        out[f"ret_{h}"] = close.pct_change(h) * 100.0

    # Order-flow normalized
    out["delta_norm"] = (out["delta"] / vol).fillna(0.0)
    out["delta_sum_5_norm"] = (
        out["delta"].rolling(5, min_periods=1).sum() / out["volume"].rolling(5, min_periods=1).sum().replace(0, np.nan)
    ).fillna(0.0)
    out["delta_sum_20_norm"] = (
        out["delta"].rolling(20, min_periods=1).sum() / out["volume"].rolling(20, min_periods=1).sum().replace(0, np.nan)
    ).fillna(0.0)

    vol_base = out["volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)
    out["cvd_slope_5"] = (out["cvd"].diff(5) / (vol_base * 5.0)).fillna(0.0)
    out["cvd_slope_20"] = (out["cvd"].diff(20) / (vol_base * 20.0)).fillna(0.0)
    out["trades_per_vol"] = (out["num_trades"] / vol).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Signed body direction (-1..+1 relative to candle range)
    c_range = (out["high"] - out["low"]).replace(0, np.nan)
    out["body_dir"] = ((out["close"] - out["open"]) / c_range).fillna(0.0)

    # Rolling liquidity highs/lows (previous candles only -> ZERO look-ahead leakage!)
    prev_high_20 = out["high"].shift(1).rolling(20, min_periods=5).max()
    prev_low_20 = out["low"].shift(1).rolling(20, min_periods=5).min()
    prev_high_50 = out["high"].shift(1).rolling(50, min_periods=10).max()
    prev_low_50 = out["low"].shift(1).rolling(50, min_periods=10).min()

    out["dist_high_20"] = ((close - prev_high_20) / close * 100.0).fillna(0.0)
    out["dist_low_20"] = ((close - prev_low_20) / close * 100.0).fillna(0.0)
    out["dist_high_50"] = ((close - prev_high_50) / close * 100.0).fillna(0.0)
    out["dist_low_50"] = ((close - prev_low_50) / close * 100.0).fillna(0.0)

    # Liquidity sweep flags (wick went past prev 20 high/low, close rejected back inside)
    out["swept_high_20"] = ((out["high"] > prev_high_20) & (out["close"] < prev_high_20)).astype(np.float32)
    out["swept_low_20"] = ((out["low"] < prev_low_20) & (out["close"] > prev_low_20)).astype(np.float32)

    # Volatility regime (ATR%)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.rolling(14, min_periods=1).mean()
    out["atr_pct_14"] = (atr_14 / close * 100.0).fillna(0.0)
    atr_60 = tr.rolling(60, min_periods=1).mean().replace(0, np.nan)
    out["vol_regime_ratio"] = (atr_14 / atr_60).fillna(1.0)

    # Distance from EMAs
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    out["ema_dist_20"] = ((close - ema20) / close * 100.0).fillna(0.0)
    out["ema_dist_50"] = ((close - ema50) / close * 100.0).fillna(0.0)

    # Macro context
    out["funding_rate"] = pd.to_numeric(out["funding_rate"], errors="coerce").fillna(0.0)
    out["fng_value"] = pd.to_numeric(out["fng_value"], errors="coerce").fillna(50.0)

    # Cyclical UTC time features
    ts = pd.to_datetime(out["timestamp"], utc=True)
    hour = ts.dt.hour + ts.dt.minute / 60.0
    dow = ts.dt.dayofweek
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    # Replace any inf values cleanly
    out[FEATURE_COLS] = out[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def create_labels(
    df: pd.DataFrame,
    horizon: int = 12,
    tp_pct: float = 0.0045,
    sl_pct: float = 0.0030,
) -> np.ndarray:
    """
    Triple-barrier inspired target (learning-based labeling):
      2 = LONG  (price hits +tp_pct before -sl_pct within horizon candles)
      0 = SHORT (price hits -tp_pct before +sl_pct within horizon candles)
      1 = CHOP / NO_TRADE (unclear / whipsaw / trap)
    """
    close = df["close"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    n = len(df)
    labels = np.ones(n, dtype=np.int64)  # default = 1 (CHOP)

    for i in range(n - horizon):
        entry = close[i]
        if entry <= 0:
            continue
        up_tp = entry * (1.0 + tp_pct)
        up_sl = entry * (1.0 - sl_pct)
        dn_tp = entry * (1.0 - tp_pct)
        dn_sl = entry * (1.0 + sl_pct)

        long_hit = False
        short_hit = False

        for j in range(1, horizon + 1):
            hi = high[i + j]
            lo = low[i + j]
            # Conservative check: SL first if both touched inside same candle
            if lo <= up_sl:
                break
            if hi >= up_tp:
                long_hit = True
                break

        for j in range(1, horizon + 1):
            hi = high[i + j]
            lo = low[i + j]
            if hi >= dn_sl:
                break
            if lo <= dn_tp:
                short_hit = True
                break

        if long_hit and not short_hit:
            labels[i] = 2
        elif short_hit and not long_hit:
            labels[i] = 0
        else:
            labels[i] = 1

    return labels
