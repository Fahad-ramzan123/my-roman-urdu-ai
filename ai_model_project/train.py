import math
import os
import time
from contextlib import nullcontext
import numpy as np
import torch
from config import (
    ACTIVE_PROFILE, CHECKPOINT_DIR, LAST_CHECKPOINT_PATH, BEST_CHECKPOINT_PATH,
    TRAIN_CONFIG, FORCE_FRESH_START, TRAIN_BIN_PATH, VAL_BIN_PATH, get_model_config
)
from dataset import BinaryTokenDataset
from model import LanguageModel


def _get_hf_api():
    repo_id = os.getenv("HF_REPO_ID", "").strip()
    token = os.getenv("HF_TOKEN", "").strip()
    if not repo_id or not token:
        return None, None, None
    try:
        from huggingface_hub import HfApi
        return HfApi(token=token), repo_id, token
    except Exception as e:
        print(f"[HF WARN] huggingface_hub load nahi hua: {e}")
        return None, None, None


def hf_download_checkpoints():
    api, repo_id, token = _get_hf_api()
    if not api:
        return
    from huggingface_hub import hf_hub_download
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ("last_checkpoint.pt", "best_model.pt"):
        local_p = CHECKPOINT_DIR / fname
        if local_p.exists():
            continue
        try:
            print(f"[HF] Checking remote {repo_id}/{fname} ...")
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                repo_type="model",
                token=token,
                local_dir=str(CHECKPOINT_DIR),
            )
            print(f"[HF] Downloaded checkpoint: {downloaded}")
        except Exception:
            print(f"[HF] {fname} abhi repo me nahi hai (fresh start).")


def hf_upload_checkpoint(path, step: int):
    api, repo_id, _ = _get_hf_api()
    if not api or not path.exists():
        return
    try:
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=path.name,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Checkpoint {path.name} @ step {step + 1}",
        )
        print(f"    [HF SAVED] {path.name} -> {repo_id} (step {step + 1})")
    except Exception as e:
        print(f"    [HF WARN] Upload fail ({path.name}): {e}")


def get_device():
    return ("cuda" if torch.cuda.is_available() else "cpu") if TRAIN_CONFIG["device"] == "auto" else TRAIN_CONFIG["device"]


def get_amp_setup(device: str):
    if not TRAIN_CONFIG.get("use_amp", False) or device != "cuda":
        return nullcontext(), False, None
    # A100/L4 par bf16 best hai; T4 par fp16 + GradScaler
    if torch.cuda.is_bf16_supported():
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16), False, "bfloat16"
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16), True, "float16"


def wipe_checkpoints(reason: str):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    for p in CHECKPOINT_DIR.glob("*.pt"):
        p.unlink(missing_ok=True)
    print(f"[!] Checkpoints wipe ({reason}). Fresh start...")


def get_lr(step: int):
    lr = TRAIN_CONFIG["learning_rate"]
    min_lr = TRAIN_CONFIG["min_lr"]
    warmup = TRAIN_CONFIG["warmup_steps"]
    max_steps = TRAIN_CONFIG["max_steps"]
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    progress = min(1.0, max(0.0, (step - warmup) / max(1, max_steps - warmup)))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_val_loss(model, val_ds, batch_size, eval_batches, amp_ctx):
    model.eval()
    losses = []
    for _ in range(eval_batches):
        x, y = val_ds.get_batch(batch_size)
        with amp_ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    seed = TRAIN_CONFIG["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = get_device()
    cfg = get_model_config()
    block_size = cfg["max_seq_len"]
    batch_size = TRAIN_CONFIG["batch_size"]
    grad_accum = max(1, int(TRAIN_CONFIG.get("gradient_accumulation_steps", 1)))
    amp_ctx, use_scaler, amp_dtype = get_amp_setup(device)

    print("=" * 72)
    print(f"  TRAINING | Profile: {ACTIVE_PROFILE} | Device: {device} | AMP: {amp_dtype or 'off'}")
    print(f"  Batch: {batch_size} x {grad_accum} (effective {batch_size * grad_accum}) | seq_len: {block_size}")
    print("=" * 72)

    train_ds = BinaryTokenDataset(TRAIN_BIN_PATH, block_size, device)
    val_ds = BinaryTokenDataset(VAL_BIN_PATH, block_size, device)
    model = LanguageModel(cfg).to(device)
    model.gradient_checkpointing = bool(TRAIN_CONFIG.get("gradient_checkpointing", False))

    n_params = model.count_parameters()
    print(f"[*] Train tokens: {train_ds.n_tokens:,} | Val tokens: {val_ds.n_tokens:,}")
    print(f"[*] Model Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    print(f"[*] Gradient Checkpointing: {model.gradient_checkpointing}")
    print(f"[*] Checkpoints Dir: {CHECKPOINT_DIR}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG["learning_rate"],
        weight_decay=TRAIN_CONFIG["weight_decay"],
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if FORCE_FRESH_START:
        wipe_checkpoints("FORCE_FRESH_START=True")
    else:
        hf_download_checkpoints()

    start_step, best_val_loss = 0, float("inf")
    if LAST_CHECKPOINT_PATH.exists() and not FORCE_FRESH_START:
        ckpt = torch.load(LAST_CHECKPOINT_PATH, map_location=device, weights_only=False)
        if ckpt.get("model_cfg") != cfg:
            wipe_checkpoints("Purani checkpoint is model size se match nahi karti")
        else:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if use_scaler and "scaler" in ckpt and ckpt["scaler"] is not None:
                scaler.load_state_dict(ckpt["scaler"])
            start_step = ckpt["step"] + 1
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            print(f"[+] Resume: Step {start_step} se aage (best_val_loss={best_val_loss:.4f})")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tokens_per_step = batch_size * grad_accum * block_size
    log_interval = 10

    for step in range(start_step, TRAIN_CONFIG["max_steps"]):
        lr = get_lr(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x, y = train_ds.get_batch(batch_size)
            with amp_ctx:
                _, loss = model(x, y)
                scaled_loss = loss / grad_accum
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_loss += loss.item() / grad_accum

        if use_scaler:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CONFIG["grad_clip"])
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        is_last = (step + 1) == TRAIN_CONFIG["max_steps"]
        if (step + 1) % log_interval == 0 or step == start_step or is_last:
            elapsed = max(1e-6, time.time() - t0)
            steps_done = (step - start_step) + 1
            tok_s = (steps_done * tokens_per_step) / elapsed
            ppl = min(math.exp(step_loss), 1e9) if step_loss < 20 else float("inf")
            print(
                f"Step {step+1:5d}/{TRAIN_CONFIG['max_steps']} | loss: {step_loss:.4f} | "
                f"ppl: {ppl:8.2f} | lr: {lr:.2e} | {tok_s:,.0f} tok/s | {elapsed:.1f}s"
            )

        if (step + 1) % TRAIN_CONFIG["eval_interval"] == 0 or is_last:
            val_loss = estimate_val_loss(model, val_ds, batch_size, TRAIN_CONFIG["eval_batches"], amp_ctx)
            print(f"    [VAL] Step {step+1}: val_loss = {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "model": model.state_dict(),
                        "model_cfg": cfg,
                        "step": step,
                        "val_loss": val_loss,
                    },
                    BEST_CHECKPOINT_PATH,
                )
                print(f"    [*] New best model saved! val_loss={val_loss:.4f}")
                hf_upload_checkpoint(BEST_CHECKPOINT_PATH, step)

        if (step + 1) % TRAIN_CONFIG["save_interval"] == 0 or is_last:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if use_scaler else None,
                    "model_cfg": cfg,
                    "step": step,
                    "best_val_loss": best_val_loss,
                },
                LAST_CHECKPOINT_PATH,
            )
            hf_upload_checkpoint(LAST_CHECKPOINT_PATH, step)

    print("=" * 72)
    print("[SUCCESS] Training mukammal! Checkpoints:", CHECKPOINT_DIR)
    print("=" * 72)


if __name__ == "__main__":
    main()
