import os
from pathlib import Path

AI_MODEL_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = AI_MODEL_DIR.parent
TOKENIZER_PROJECT_DIR = WORKSPACE_DIR / "my_tokenizer_project"

# Env vars se Colab/Drive paths override kiye ja sakte hain (data local SSD par, checkpoints Drive par)
TOKENIZER_PATH = Path(os.getenv("AI_TOKENIZER_PATH", str(TOKENIZER_PROJECT_DIR / "my_custom_tokenizer.json")))
TRAIN_BIN_PATH = Path(os.getenv("AI_TRAIN_BIN", str(TOKENIZER_PROJECT_DIR / "tokenized_data" / "train.bin")))
VAL_BIN_PATH   = Path(os.getenv("AI_VAL_BIN", str(TOKENIZER_PROJECT_DIR / "tokenized_data" / "val.bin")))

CHECKPOINT_DIR       = Path(os.getenv("AI_CHECKPOINT_DIR", str(AI_MODEL_DIR / "checkpoints")))
LAST_CHECKPOINT_PATH = CHECKPOINT_DIR / "last_checkpoint.pt"
BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "best_model.pt"

MODEL_PRESETS = {
    # Fast local / CPU test (~13M params)
    "tiny_10m": {
        "d_model": 256,
        "n_layers": 6,
        "n_heads": 8,
        "n_kv_heads": 4,
        "d_ff": 768,
        "vocab_size": 32768,
        "max_seq_len": 256,
        "tie_weights": True,
        "dropout": 0.0,
        "rope_theta": 10000.0,
    },
    # Fast Colab Free T4 training (~45-50M params)
    "small_50m": {
        "d_model": 512,
        "n_layers": 10,
        "n_heads": 8,
        "n_kv_heads": 4,
        "d_ff": 1408,
        "vocab_size": 32768,
        "max_seq_len": 512,
        "tie_weights": True,
        "dropout": 0.05,
        "rope_theta": 10000.0,
    },
    # Best Sweet Spot for Colab Free T4 (~101M params)
    "sweet_100m": {
        "d_model": 768,
        "n_layers": 12,
        "n_heads": 12,
        "n_kv_heads": 4,
        "d_ff": 2048,
        "vocab_size": 32768,
        "max_seq_len": 512,
        "tie_weights": True,
        "dropout": 0.05,
        "rope_theta": 10000.0,
    },
    # Larger model (Colab Pro / L4 / A100 recommended, ~300M params)
    "medium_300m": {
        "d_model": 1024,
        "n_layers": 20,
        "n_heads": 16,
        "n_kv_heads": 4,
        "d_ff": 2816,
        "vocab_size": 32768,
        "max_seq_len": 1024,
        "tie_weights": True,
        "dropout": 0.0,
        "rope_theta": 10000.0,
    },
    # Original heavy preset (~500M params)
    "medium_500m": {
        "d_model": 1280,
        "n_layers": 24,
        "n_heads": 20,
        "n_kv_heads": 4,
        "d_ff": 3328,
        "vocab_size": 32768,
        "max_seq_len": 1024,
        "tie_weights": True,
        "dropout": 0.0,
        "rope_theta": 10000.0,
    },
}

ACTIVE_PROFILE = os.getenv("AI_PROFILE", "sweet_100m")

def get_model_config(profile: str | None = None):
    name = profile or ACTIVE_PROFILE
    if name not in MODEL_PRESETS:
        raise ValueError(f"Unknown profile: {name}. Available: {list(MODEL_PRESETS.keys())}")
    return dict(MODEL_PRESETS[name])

TRAIN_CONFIG = {
    "learning_rate": 3e-4,
    "min_lr": 3e-5,
    "warmup_steps": 100,
    "batch_size": 8,
    "gradient_accumulation_steps": 4,  # effective batch = 8 * 4 = 32
    "max_steps": 2000,
    "eval_interval": 100,
    "eval_batches": 10,
    "save_interval": 100,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "use_amp": True,                   # GPU par fp16/bf16 automatic (2x-3x fast)
    "gradient_checkpointing": False,   # VRAM kam pade to True kar dein
    "seed": 42,
    "device": "auto",
}

FORCE_FRESH_START = False
