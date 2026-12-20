"""
train.py — Tool 1: Learning-based Scalping Pattern & Strategy Trainer (1m / 5m)
-------------------------------------------------------------------------------
- Public HF dataset (Fahad1806/crypto-market-data) se seedha Parquet load karta hai
- Strict chronological Time-Series Split (70% train / 15% val / 15% test) — ZERO leakage
- LightGBM multi-class classifier (0=SHORT, 1=CHOP/NO_TRADE, 2=LONG)
- Realistic out-of-sample Backtest WITH trading fees (taker round-trip)
- Trained models Private HF repo (Fahad1806/my-roman-urdu-ai-checkpoints) par save!
"""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import accuracy_score, classification_report

from features import FEATURE_COLS, build_features, create_labels

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

HF_DATASET_REPO = "Fahad1806/crypto-market-data"
HF_MODELS_REPO = "Fahad1806/my-roman-urdu-ai-checkpoints"

# Default triple-barrier settings per timeframe (learning-based target)
TF_DEFAULTS = {
    "1m": {"horizon": 15, "tp_pct": 0.0035, "sl_pct": 0.0022, "fee_pct": 0.0008},
    "5m": {"horizon": 12, "tp_pct": 0.0060, "sl_pct": 0.0038, "fee_pct": 0.0008},
}


def load_parquet_from_hf(symbol: str, tf: str) -> pd.DataFrame:
    fname = f"{symbol}_{tf}.parquet"
    print(f"[*] Loading {HF_DATASET_REPO}/{fname} ...")
    path = hf_hub_download(repo_id=HF_DATASET_REPO, filename=fname, repo_type="dataset")
    df = pd.read_parquet(path)
    print(f"    Loaded {len(df):,} rows ({df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]})")
    return df


def backtest_predictions(
    df_test: pd.DataFrame,
    probs: np.ndarray,
    horizon: int,
    tp_pct: float,
    sl_pct: float,
    fee_pct: float,
    conf_thresh: float = 0.55,
) -> dict:
    """Realistic non-overlapping trade simulation with round-trip fees."""
    close = df_test["close"].to_numpy(dtype=np.float64)
    high = df_test["high"].to_numpy(dtype=np.float64)
    low = df_test["low"].to_numpy(dtype=np.float64)
    n = len(df_test)

    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    pnls = []
    wins = 0
    i = 0

    while i < n - horizon:
        p_short, p_chop, p_long = probs[i]
        side = 0
        if p_long >= conf_thresh and p_long > p_short:
            side = 1
        elif p_short >= conf_thresh and p_short > p_long:
            side = -1

        if side == 0:
            i += 1
            continue

        entry = close[i]
        exit_pnl = (close[i + horizon] - entry) / entry * side
        exit_step = horizon

        for j in range(1, horizon + 1):
            hi = high[i + j]
            lo = low[i + j]
            if side == 1:
                if lo <= entry * (1.0 - sl_pct):
                    exit_pnl = -sl_pct
                    exit_step = j
                    break
                if hi >= entry * (1.0 + tp_pct):
                    exit_pnl = tp_pct
                    exit_step = j
                    break
            else:
                if hi >= entry * (1.0 + sl_pct):
                    exit_pnl = -sl_pct
                    exit_step = j
                    break
                if lo <= entry * (1.0 - tp_pct):
                    exit_pnl = tp_pct
                    exit_step = j
                    break

        net_pnl = exit_pnl - fee_pct
        pnls.append(net_pnl)
        if net_pnl > 0:
            wins += 1
        equity *= (1.0 + net_pnl)
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
        i += max(1, exit_step)

    n_trades = len(pnls)
    gross_profit = sum(p for p in pnls if p > 0)
    gross_loss = abs(sum(p for p in pnls if p < 0))
    pf = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    return {
        "conf_thresh": conf_thresh,
        "trades": n_trades,
        "win_rate_pct": round((wins / n_trades * 100.0) if n_trades else 0.0, 2),
        "net_return_pct": round((equity - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "profit_factor": round(pf, 3),
        "fee_round_trip_pct": round(fee_pct * 100.0, 4),
    }


def upload_to_hf(local_path: Path, repo_subpath: str):
    token = os.getenv("HF_TOKEN", "").strip()
    if not token or not local_path.exists():
        return
    try:
        api = HfApi(token=token)
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_subpath,
            repo_id=HF_MODELS_REPO,
            repo_type="model",
            commit_message=f"Upload scalping model artifact: {repo_subpath}",
        )
        print(f"[HF SAVED] {repo_subpath} -> {HF_MODELS_REPO}")
    except Exception as e:
        print(f"[HF WARN] Upload failed ({repo_subpath}): {e}")


def train_one(symbol: str, tf: str, use_gpu: bool = False):
    cfg = TF_DEFAULTS.get(tf, TF_DEFAULTS["5m"])
    horizon = cfg["horizon"]
    tp_pct = cfg["tp_pct"]
    sl_pct = cfg["sl_pct"]
    fee_pct = cfg["fee_pct"]

    print("\n" + "=" * 72)
    print(f"  SCALPING TRAIN | {symbol} | {tf} | H={horizon} TP={tp_pct*100:.2f}% SL={sl_pct*100:.2f}%")
    print("=" * 72)

    raw_df = load_parquet_from_hf(symbol, tf)
    feat_df = build_features(raw_df)
    labels = create_labels(feat_df, horizon=horizon, tp_pct=tp_pct, sl_pct=sl_pct)

    # Drop tail horizon rows (no future outcome yet) + initial warmup
    valid_end = len(feat_df) - horizon
    start_idx = 60
    X = feat_df[FEATURE_COLS].iloc[start_idx:valid_end]
    y = labels[start_idx:valid_end]
    meta_df = feat_df.iloc[start_idx:valid_end].reset_index(drop=True)

    # Strict chronological split (70% / 15% / 15%)
    n = len(X)
    t1 = int(n * 0.70)
    t2 = int(n * 0.85)
    X_train, y_train = X.iloc[:t1], y[:t1]
    X_val, y_val = X.iloc[t1:t2], y[t1:t2]
    X_test, y_test = X.iloc[t2:], y[t2:]
    df_test = meta_df.iloc[t2:].reset_index(drop=True)

    unique, counts = np.unique(y_train, return_counts=True)
    dist = {int(k): int(v) for k, v in zip(unique, counts)}
    print(f"[*] Split sizes -> Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
    print(f"[*] Train label dist (0=SHORT, 1=CHOP, 2=LONG): {dist}")

    model = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=100000,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=80,
        reg_alpha=1.0,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        device="gpu" if use_gpu else "cpu",
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(60, verbose=False), log_evaluation(200)],
    )

    probs_test = model.predict_proba(X_test)
    preds_test = np.argmax(probs_test, axis=1)
    acc = accuracy_score(y_test, preds_test)
    print(f"\n[*] Out-of-sample Test Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, preds_test, target_names=["SHORT", "CHOP", "LONG"], zero_division=0))

    # Top 12 learned features (model ne KHUD kya sab se zaroori seekha)
    imp = sorted(zip(FEATURE_COLS, model.feature_importances_), key=lambda kv: kv[1], reverse=True)
    top_features = [{"feature": k, "importance": int(v)} for k, v in imp[:12]]
    print("[*] Top Learned Features:")
    for item in top_features[:8]:
        print(f"    {item['feature']:22s}: {item['importance']}")

    # Backtest across multiple confidence thresholds
    backtests = []
    print("\n[*] Out-of-Sample Backtest (fees included):")
    for th in (0.45, 0.50, 0.55, 0.60):
        bt = backtest_predictions(df_test, probs_test, horizon, tp_pct, sl_pct, fee_pct, conf_thresh=th)
        backtests.append(bt)
        print(
            f"    conf>={th:.2f} | trades={bt['trades']:5d} | win={bt['win_rate_pct']:5.1f}% | "
            f"net={bt['net_return_pct']:+7.2f}% | dd={bt['max_drawdown_pct']:5.2f}% | PF={bt['profit_factor']:.2f}"
        )

    # Save model + metrics
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"scalp_{symbol}_{tf}.joblib"
    metrics_path = MODELS_DIR / f"scalp_{symbol}_{tf}_metrics.json"

    bundle = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "symbol": symbol,
        "timeframe": tf,
        "horizon": horizon,
        "tp_pct": tp_pct,
        "sl_pct": sl_pct,
        "fee_pct": fee_pct,
        "classes": ["SHORT", "CHOP", "LONG"],
    }
    joblib.dump(bundle, model_path)

    metrics = {
        "symbol": symbol,
        "timeframe": tf,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "test_accuracy": round(float(acc), 4),
        "best_iteration": int(getattr(model, "best_iteration_", 0) or 0),
        "top_features": top_features,
        "backtests": backtests,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {model_path.name} & {metrics_path.name}")

    # Backup to Private HF repo
    upload_to_hf(model_path, f"tools/scalping_engine/{model_path.name}")
    upload_to_hf(metrics_path, f"tools/scalping_engine/{metrics_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Train learning-based scalping models (1m / 5m)")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"])
    parser.add_argument("--timeframes", nargs="+", default=["1m", "5m"])
    parser.add_argument("--gpu", action="store_true", help="Use LightGBM GPU if supported")
    args = parser.parse_args()

    for sym in args.symbols:
        for tf in args.timeframes:
            try:
                train_one(sym, tf, use_gpu=args.gpu)
            except Exception as e:
                print(f"[ERROR] {sym} {tf} failed: {e}")


if __name__ == "__main__":
    main()
