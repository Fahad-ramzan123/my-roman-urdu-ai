"""
sft_train.py — Stage 2 Chat Fine-Tuning (SFT) on top of Stage 1 best_model.pt
------------------------------------------------------------------------------
- Hugging Face private repo se Stage 1 'best_model.pt' load karta hai
- Sirf <|assistant|> ... <|eos|> tokens par loss calculate karta hai (prompt masked!)
  taake model story sunane ke bajaye User ke sawal ka SEEDHA jawab de!
- Trained model ko 'sft_best_model.pt' ke naam se Hugging Face par upload karta hai!
"""

import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

from model import LanguageModel

BASE_DIR = Path(__file__).resolve().parent
TOKENIZER_PATH = Path(os.getenv("AI_TOKENIZER_PATH", str(BASE_DIR.parent / "my_tokenizer_project" / "my_custom_tokenizer.json")))
SFT_JSONL_PATH = Path(os.getenv("SFT_JSONL_PATH", str(BASE_DIR / "sft_data.jsonl")))
CKPT_DIR = Path(os.getenv("AI_CHECKPOINT_DIR", str(BASE_DIR / "checkpoints")))
SFT_BEST_PATH = CKPT_DIR / "sft_best_model.pt"

HF_REPO_ID = os.getenv("HF_REPO_ID", "Fahad1806/my-roman-urdu-ai-checkpoints")
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()


def encode_sft_example(tok: Tokenizer, ex: dict, max_seq_len: int):
    prompt_str = f"<|system|>{ex['system']}\n<|user|>{ex['user']}\n<|assistant|>"
    answer_str = f"{ex['assistant']}<|eos|>"

    p_ids = tok.encode(prompt_str).ids
    a_ids = tok.encode(answer_str).ids

    full = (p_ids + a_ids)[:max_seq_len]
    labels = ([-100] * len(p_ids) + a_ids)[:max_seq_len]

    # Need at least 1 supervised assistant token
    if len(full) < 4 or all(l == -100 for l in labels[1:]):
        return None
    return full, labels


def make_batch(examples, batch_size: int, pad_id: int, device: str):
    chosen = random.sample(examples, min(batch_size, len(examples)))
    max_len = max(len(x[0]) for x in chosen)
    x_mat = torch.full((len(chosen), max_len - 1), pad_id, dtype=torch.long)
    y_mat = torch.full((len(chosen), max_len - 1), -100, dtype=torch.long)
    for i, (ids, lbs) in enumerate(chosen):
        seq_len = len(ids) - 1
        x_mat[i, :seq_len] = torch.tensor(ids[:-1], dtype=torch.long)
        y_mat[i, :seq_len] = torch.tensor(lbs[1:], dtype=torch.long)
    return x_mat.to(device), y_mat.to(device)


def get_base_checkpoint(device: str):
    local_best = CKPT_DIR / "best_model.pt"
    if local_best.exists():
        print(f"[*] Loading local Stage 1 base model: {local_best}")
        return torch.load(local_best, map_location=device, weights_only=False)
    if HF_TOKEN and HF_REPO_ID:
        print(f"[HF] Downloading Stage 1 best_model.pt from {HF_REPO_ID} ...")
        p = hf_hub_download(repo_id=HF_REPO_ID, filename="best_model.pt", repo_type="model", token=HF_TOKEN)
        return torch.load(p, map_location=device, weights_only=False)
    raise FileNotFoundError("Stage 1 best_model.pt nahi mila (local ya HF par).")


def main():
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    if use_amp and torch.cuda.is_bf16_supported():
        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        use_scaler = False
        amp_name = "bfloat16"
    elif use_amp:
        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        use_scaler = True
        amp_name = "float16"
    else:
        amp_ctx = nullcontext()
        use_scaler = False
        amp_name = "off"

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    pad_id = tok.token_to_id("<|pad|>") or 0

    ckpt = get_base_checkpoint(device)
    cfg = ckpt["model_cfg"]
    model = LanguageModel(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"[OK] Stage 1 loaded! params={model.count_parameters()/1e6:.2f}M | step={ckpt.get('step')} | AMP={amp_name}")

    # Load & tokenize SFT examples
    raw_lines = [json.loads(line) for line in SFT_JSONL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    examples = []
    for ex in raw_lines:
        item = encode_sft_example(tok, ex, cfg["max_seq_len"])
        if item is not None:
            examples.append(item)

    random.shuffle(examples)
    val_n = max(50, int(len(examples) * 0.08))
    val_ex = examples[:val_n]
    train_ex = examples[val_n:]
    print(f"[*] SFT examples -> Train: {len(train_ex):,} | Val: {len(val_ex):,}")

    # Fine-tuning hyperparams (chhota LR taake Stage 1 English na bhule!)
    max_steps = int(os.getenv("SFT_STEPS", "600"))
    batch_size = int(os.getenv("SFT_BATCH", "8"))
    grad_accum = 2
    lr_max = 6e-5
    lr_min = 6e-6
    warmup = 30

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.05, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    t0 = time.time()

    for step in range(max_steps):
        if step < warmup:
            lr = lr_max * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, max_steps - warmup)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            xb, yb = make_batch(train_ex, batch_size, pad_id, device)
            with amp_ctx:
                logits, _ = model(xb)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), ignore_index=-100)
                scaled = loss / grad_accum
            if use_scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            step_loss += loss.item() / grad_accum

        if use_scaler:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if (step + 1) % 25 == 0 or step == 0 or (step + 1) == max_steps:
            print(f"Step {step+1:4d}/{max_steps} | sft_loss: {step_loss:.4f} | lr: {lr:.2e} | {time.time()-t0:.1f}s")

        if (step + 1) % 100 == 0 or (step + 1) == max_steps:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(10):
                    xb, yb = make_batch(val_ex, batch_size, pad_id, device)
                    with amp_ctx:
                        logits, _ = model(xb)
                        vloss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), ignore_index=-100)
                    val_losses.append(vloss.item())
            mean_val = sum(val_losses) / len(val_losses)
            print(f"    [VAL] Step {step+1}: sft_val_loss = {mean_val:.4f}")
            if mean_val < best_val:
                best_val = mean_val
                torch.save(
                    {"model": model.state_dict(), "model_cfg": cfg, "step": step, "val_loss": mean_val, "stage": "sft"},
                    SFT_BEST_PATH,
                )
                print(f"    [*] Saved new best SFT model: {SFT_BEST_PATH.name} (val_loss={mean_val:.4f})")

    if HF_TOKEN and HF_REPO_ID and SFT_BEST_PATH.exists():
        try:
            api = HfApi(token=HF_TOKEN)
            api.upload_file(
                path_or_fileobj=str(SFT_BEST_PATH),
                path_in_repo="sft_best_model.pt",
                repo_id=HF_REPO_ID,
                repo_type="model",
                commit_message=f"Stage 2 SFT Roman Urdu + Trading Chat (val_loss={best_val:.4f})",
            )
            print(f"[HF SAVED] sft_best_model.pt -> {HF_REPO_ID}")
        except Exception as e:
            print(f"[HF WARN] Upload failed: {e}")

    print("[SUCCESS] Stage 2 Chat Fine-Tuning mukammal!")


if __name__ == "__main__":
    main()
