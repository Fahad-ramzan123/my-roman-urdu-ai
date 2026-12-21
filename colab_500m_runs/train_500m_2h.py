"""
train_500m_2h.py — 500M (443.09M params) 2-Hour Time-Boxed Pretraining Stage Runner
------------------------------------------------------------------------------------
Features:
- Uses 'medium_500m' (443.09M params) from ai_model_project/config.py + model.py
- T4 GPU safe: AMP (bf16/fp16) + gradient_checkpointing=True + grad_accum
- Streams clean real-life knowledge (HuggingFaceFW/fineweb-edu sample-10BT)
  -> NO 50 GB disk needed! Resumes at exact document offset every stage!
- Strictly saves ONLY at the END of each 2-hour stage (no mid-run checkpoints):
    - v500m/latest_stage.pt   (model + optimizer + scaler + config)
    - v500m/run_state.json    (stage_num, total_tokens, docs_seen, total_hours, last_loss)
- Isolated under HF 'v500m/' folder so old scalping models & memory.db stay 100% SAFE!
"""

import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent
AI_DIR = BASE_DIR.parent / "ai_model_project"
TOK_PATH = BASE_DIR.parent / "my_tokenizer_project" / "my_custom_tokenizer.json"
sys.path.insert(0, str(AI_DIR))

from config import get_model_config
from model import LanguageModel

LOCAL_OUT = BASE_DIR / "state"
STATE_FILE = LOCAL_OUT / "run_state.json"
CKPT_FILE = LOCAL_OUT / "latest_stage.pt"

HF_REPO_ID = os.getenv("HF_REPO_ID", "Fahad1806/my-roman-urdu-ai-checkpoints")
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
REMOTE_PREFIX = "v500m"


def get_amp_setup(device: str):
    if device != "cuda":
        return nullcontext(), False, "cpu"
    if torch.cuda.is_bf16_supported():
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16), False, "bfloat16"
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16), True, "float16"


def download_remote_state():
    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    if not HF_TOKEN:
        return None
    try:
        sp = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=f"{REMOTE_PREFIX}/run_state.json",
            repo_type="model",
            token=HF_TOKEN,
        )
        state = json.loads(Path(sp).read_text(encoding="utf-8"))
        cp = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=f"{REMOTE_PREFIX}/latest_stage.pt",
            repo_type="model",
            token=HF_TOKEN,
        )
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        # Return cached checkpoint path to avoid extra disk copy
        return state, Path(cp)
    except Exception:
        print("[v500m] No previous stage on HF -> starting fresh from Stage #001!")
        return None


def upload_remote_state(state: dict, ckpt_path: Path):
    if not HF_TOKEN:
        print("[HF WARN] HF_TOKEN missing -> saved locally only.")
        return
    api = HfApi(token=HF_TOKEN)
    stage_num = state["stage_num"]
    print(f"[HF] Uploading Stage #{stage_num:03d} checkpoint & state ...")
    api.upload_file(
        path_or_fileobj=str(ckpt_path),
        path_in_repo=f"{REMOTE_PREFIX}/latest_stage.pt",
        repo_id=HF_REPO_ID,
        repo_type="model",
        commit_message=f"v500m Stage #{stage_num:03d} ({state['total_tokens']:,} tokens, loss={state['last_loss']:.4f})",
    )
    api.upload_file(
        path_or_fileobj=str(STATE_FILE),
        path_in_repo=f"{REMOTE_PREFIX}/run_state.json",
        repo_id=HF_REPO_ID,
        repo_type="model",
        commit_message=f"v500m run_state.json after Stage #{stage_num:03d}",
    )
    print(f"[HF SAVED] Stage #{stage_num:03d} safely stored in {HF_REPO_ID}/{REMOTE_PREFIX}/!")


def batch_stream_generator(dataset_name: str, dataset_config: str | None, tok: Tokenizer, skip_docs: int, seq_len: int, batch_size: int):
    eot_id = tok.token_to_id("<|endoftext|>") or 1
    kwargs = {"split": "train", "streaming": True}
    ds = load_dataset(dataset_name, dataset_config, **kwargs) if dataset_config else load_dataset(dataset_name, **kwargs)

    buf = []
    docs_seen = skip_docs
    skipped = 0
    for row in ds:
        if skipped < skip_docs:
            skipped += 1
            continue
        text = (row.get("text") or "").strip()
        docs_seen += 1
        if len(text) < 40:
            continue
        buf.extend(tok.encode(text).ids)
        buf.append(eot_id)

        need = batch_size * (seq_len + 1)
        while len(buf) >= need:
            chunk = buf[:need]
            buf = buf[need:]
            t = torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len + 1)
            yield t[:, :-1], t[:, 1:], docs_seen


def main():
    parser = argparse.ArgumentParser(description="500M 2-Hour Pretraining Stage Runner")
    parser.add_argument("--minutes", type=float, default=120.0, help="Exact runtime per stage (default 120 min = 2 hours)")
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu", help="HF streaming dataset")
    parser.add_argument("--dataset-config", default="sample-10BT", help="HF dataset config name")
    parser.add_argument("--batch-size", type=int, default=2, help="Micro batch size (2 is safe on 15GB T4)")
    parser.add_argument("--grad-accum", type=int, default=16, help="Effective batch = batch_size * grad_accum")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Learning rate")
    parser.add_argument("--reset", action="store_true", help="Explicitly start fresh v500m from Stage #001 (ignores HF state)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "GPU required! Runtime ko T4 GPU par set karein."
    amp_ctx, use_scaler, amp_name = get_amp_setup(device)

    cfg = get_model_config("medium_500m")
    seq_len = cfg["max_seq_len"]
    tok = Tokenizer.from_file(str(TOK_PATH))

    model = LanguageModel(cfg).to(device)
    model.gradient_checkpointing = True
    n_params = model.count_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    state = {"stage_num": 0, "total_tokens": 0, "docs_seen": 0, "total_hours": 0.0, "last_loss": 0.0}
    if not args.reset:
        remote = download_remote_state()
        if remote is not None:
            state, ckpt_path = remote
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            if use_scaler and ck.get("scaler"):
                scaler.load_state_dict(ck["scaler"])
            print(f"[+] Resumed from Stage #{state['stage_num']:03d} ({state['total_tokens']:,} tokens, docs={state['docs_seen']:,})")

    next_stage = state["stage_num"] + 1
    target_secs = args.minutes * 60.0
    print("=" * 72)
    print(f"  v500m STAGE #{next_stage:03d} | Params: {n_params/1e6:.2f}M | AMP: {amp_name}")
    print(f"  Duration: {args.minutes:.1f} min | MicroBatch: {args.batch_size} x {args.grad_accum} | seq_len: {seq_len}")
    print(f"  Dataset: {args.dataset} ({args.dataset_config}) | skip_docs={state['docs_seen']:,}")
    print("  Policy: NO mid-run checkpoints — saves ONLY when 2-hour stage finishes!")
    print("=" * 72)

    stream = batch_stream_generator(
        args.dataset, args.dataset_config, tok, state["docs_seen"], seq_len, args.batch_size
    )

    model.train()
    t0 = time.time()
    step = 0
    stage_tokens = 0
    last_loss = state["last_loss"]
    last_docs = state["docs_seen"]
    tokens_per_step = args.batch_size * args.grad_accum * seq_len

    while (time.time() - t0) < target_secs:
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb, last_docs = next(stream)
            xb, yb = xb.to(device), yb.to(device)
            with amp_ctx:
                _, loss = model(xb, yb)
                scaled = loss / args.grad_accum
            if use_scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            step_loss += loss.item() / args.grad_accum

        if use_scaler:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        step += 1
        stage_tokens += tokens_per_step
        last_loss = step_loss

        if step == 1 or step % 10 == 0:
            elapsed = time.time() - t0
            rem = max(0.0, target_secs - elapsed)
            tok_s = stage_tokens / max(1e-6, elapsed)
            ppl = min(math.exp(last_loss), 1e9) if last_loss < 20 else float("inf")
            print(
                f"Stage #{next_stage:03d} | Step {step:4d} | loss: {last_loss:.4f} | ppl: {ppl:8.2f} | "
                f"{tok_s:,.0f} tok/s | elapsed: {elapsed/60:.1f}m | left: {rem/60:.1f}m"
            )

    # Stage finished cleanly -> save & upload!
    elapsed_hrs = (time.time() - t0) / 3600.0
    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    new_state = {
        "stage_num": next_stage,
        "total_tokens": state["total_tokens"] + stage_tokens,
        "docs_seen": last_docs,
        "total_hours": round(state["total_hours"] + elapsed_hrs, 3),
        "last_loss": round(float(last_loss), 4),
    }
    STATE_FILE.write_text(json.dumps(new_state, indent=2), encoding="utf-8")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if use_scaler else None,
            "model_cfg": cfg,
            "state": new_state,
        },
        CKPT_FILE,
    )
    print(f"\n[STAGE DONE] #{next_stage:03d} | stage_tokens={stage_tokens:,} | total_tokens={new_state['total_tokens']:,} | loss={last_loss:.4f}")
    upload_remote_state(new_state, CKPT_FILE)


if __name__ == "__main__":
    main()
