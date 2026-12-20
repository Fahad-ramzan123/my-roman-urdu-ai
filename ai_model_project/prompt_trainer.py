"""
prompt_trainer.py — Prompt-Driven Continual Training Engine for TradeMind
--------------------------------------------------------------------------
AI ko seedha prompt commands se train karta hai:
  - github <repo_url>  : public GitHub repo clone karke (.md/.py/.txt/.json) se seekhe
  - url <https://...>  : webpage read karke clean text se seekhe
  - text <...>         : seedha pasted text/facts se seekhe
  - file <path>        : uploaded .txt/.md/.json/.jsonl/.csv bulk data se seekhe

Har training ke baad updated model save hota hai (aur HF token ho to HF par backup bhi!).
"""

import csv
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import requests
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from identity import get_system_prompt

ALLOWED_EXTS = {".md", ".txt", ".py", ".json", ".jsonl", ".csv"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}


def _clean_html(raw: str) -> str:
    txt = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", raw or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    txt = re.sub(r"\s+", " ", txt)
    return txt.strip()


def chunk_text(text: str, chunk_chars: int = 420, max_chunks: int = 250) -> list[str]:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return []
    chunks = []
    for i in range(0, len(text), chunk_chars):
        part = text[i : i + chunk_chars].strip()
        if len(part) >= 20:
            chunks.append(part)
        if len(chunks) >= max_chunks:
            break
    return chunks


def samples_from_github(repo_url: str, max_files: int = 60, max_chunks: int = 300) -> tuple[list[dict], str]:
    repo_url = repo_url.strip()
    if not repo_url.startswith("https://github.com/"):
        raise ValueError("Sirf valid public https://github.com/... URL dein.")
    tmp_dir = Path(tempfile.mkdtemp(prefix="tm_learn_gh_"))
    try:
        print(f"[LEARN] Cloning {repo_url} ...")
        res = subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(tmp_dir / "repo")],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Git clone failed: {res.stderr[:400]}")

        repo_root = tmp_dir / "repo"
        texts = []
        file_count = 0
        for p in sorted(repo_root.rglob("*")):
            if file_count >= max_files:
                break
            if not p.is_file() or p.suffix.lower() not in ALLOWED_EXTS:
                continue
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            try:
                if p.stat().st_size > 200_000:
                    continue
                content = p.read_text(encoding="utf-8", errors="ignore").strip()
                if len(content) < 30:
                    continue
                rel = p.relative_to(repo_root)
                texts.append((str(rel), content))
                file_count += 1
            except Exception:
                continue

        samples = []
        for rel, content in texts:
            for ch in chunk_text(content, chunk_chars=380, max_chunks=20):
                samples.append({"prompt": f"GitHub file {rel} se seekha hua knowledge batao:", "answer": ch})
                if len(samples) >= max_chunks:
                    break
            if len(samples) >= max_chunks:
                break

        summary = f"GitHub repo {repo_url} ({file_count} files, {len(samples)} chunks)"
        return samples, summary
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def samples_from_url(url: str, max_chunks: int = 120) -> tuple[list[dict], str]:
    url = url.strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("Valid http:// ya https:// URL dein.")
    print(f"[LEARN] Fetching {url} ...")
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; TradeMindLearner/1.0)"}, timeout=25)
    r.raise_for_status()
    clean = _clean_html(r.text)
    chunks = chunk_text(clean, chunk_chars=400, max_chunks=max_chunks)
    samples = [{"prompt": f"Website {url} se kya seekha?", "answer": ch} for ch in chunks]
    return samples, f"Website {url} ({len(samples)} chunks)"


def samples_from_text(text: str) -> tuple[list[dict], str]:
    chunks = chunk_text(text, chunk_chars=380, max_chunks=200)
    if not chunks and text.strip():
        chunks = [text.strip()]
    samples = [{"prompt": "Ye knowledge yaad rakho aur samjhao:", "answer": ch} for ch in chunks]
    return samples, f"Custom text ({len(samples)} chunks)"


def samples_from_file(path_str: str, max_chunks: int = 800) -> tuple[list[dict], str]:
    p = Path(path_str.strip().strip('"'))
    if not p.exists():
        raise FileNotFoundError(f"File nahi mili: {p}")

    samples = []
    ext = p.suffix.lower()
    if ext == ".jsonl":
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            u = str(obj.get("user") or obj.get("prompt") or obj.get("instruction") or "Seekho:")
            a = str(obj.get("assistant") or obj.get("answer") or obj.get("output") or obj.get("text") or "")
            if a.strip():
                samples.append({"prompt": u.strip(), "answer": a.strip()[:500]})
            if len(samples) >= max_chunks:
                break
    elif ext == ".csv":
        with p.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                txt = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
                if txt:
                    samples.append({"prompt": f"{p.name} data samjhao:", "answer": txt[:450]})
                if len(samples) >= max_chunks:
                    break
    else:
        raw = p.read_text(encoding="utf-8", errors="ignore")
        for ch in chunk_text(raw, chunk_chars=400, max_chunks=max_chunks):
            samples.append({"prompt": f"File {p.name} ka knowledge batao:", "answer": ch})

    return samples, f"File {p.name} ({len(samples)} chunks)"


def finetune_on_samples(
    model,
    tokenizer: Tokenizer,
    model_cfg: dict,
    samples: list[dict],
    device: str,
    save_path: Path,
    steps: int = 60,
    batch_size: int = 4,
    lr: float = 4e-5,
) -> dict:
    if not samples:
        raise ValueError("Koi seekhne wala text/sample nahi mila!")

    sys_prompt = get_system_prompt()
    pad_id = tokenizer.token_to_id("<|pad|>") or 0
    max_seq = model_cfg["max_seq_len"]

    encoded = []
    for s in samples:
        p_ids = tokenizer.encode(f"<|system|>{sys_prompt}\n<|user|>{s['prompt']}\n<|assistant|>").ids
        a_ids = tokenizer.encode(f"{s['answer']}<|eos|>").ids
        full = (p_ids + a_ids)[:max_seq]
        lbls = ([-100] * len(p_ids) + a_ids)[:max_seq]
        if len(full) >= 4 and not all(x == -100 for x in lbls[1:]):
            encoded.append((full, lbls))

    if not encoded:
        raise ValueError("Encoded samples empty hain!")

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else nullcontext()
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    model.train()
    t0 = time.time()
    losses = []

    import random
    actual_steps = max(10, min(steps, max(20, len(encoded) * 3)))
    for step in range(actual_steps):
        batch = random.sample(encoded, min(batch_size, len(encoded)))
        max_len = max(len(b[0]) for b in batch)
        xb = torch.full((len(batch), max_len - 1), pad_id, dtype=torch.long)
        yb = torch.full((len(batch), max_len - 1), -100, dtype=torch.long)
        for i, (ids, lbs) in enumerate(batch):
            L = len(ids) - 1
            xb[i, :L] = torch.tensor(ids[:-1], dtype=torch.long)
            yb[i, :L] = torch.tensor(lbs[1:], dtype=torch.long)
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            logits, _ = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())

        if (step + 1) % 15 == 0 or step == 0 or (step + 1) == actual_steps:
            print(f"  [TRAIN] Step {step+1:3d}/{actual_steps} | loss: {loss.item():.4f} | {time.time()-t0:.1f}s")

    model.eval()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "model_cfg": model_cfg, "stage": "continual_prompt_train", "val_loss": float(losses[-1])},
        save_path,
    )
    return {
        "samples": len(encoded),
        "steps": actual_steps,
        "start_loss": round(losses[0], 4),
        "end_loss": round(losses[-1], 4),
        "seconds": round(time.time() - t0, 1),
        "saved_to": str(save_path),
    }
