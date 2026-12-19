"""
generate.py (Upgraded Safe Tester)
- Model weights ko KABHI change nahi karta (read-only / no_grad).
- Mode 1: val.bin se random prompts utha kar ground-truth se compare karta hai.
- Mode 2: Aap manually koi bhi prompt likh kar test kar sakte hain.
- Har baar alag seed/temperature se naya output deta hai.
"""
import argparse
import random
import sys
import numpy as np
import torch
from tokenizers import Tokenizer

from config import (
    TOKENIZER_PATH,
    VAL_BIN_PATH,
    BEST_CHECKPOINT_PATH,
    LAST_CHECKPOINT_PATH,
    get_model_config,
)
from model import LanguageModel

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load_model_and_tokenizer():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = BEST_CHECKPOINT_PATH if BEST_CHECKPOINT_PATH.exists() else LAST_CHECKPOINT_PATH
    if not ckpt_path.exists():
        raise FileNotFoundError("Checkpoint nahi mila. Pehle 'python train.py' chalayein.")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("model_cfg", get_model_config())
    step = ckpt.get("step", "?")
    val_loss = ckpt.get("val_loss", ckpt.get("best_val_loss", None))

    model = LanguageModel(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()  # Inference mode: weights freeze

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    print("=" * 68)
    print(f"[*] Loaded checkpoint : {ckpt_path.name}")
    print(f"[*] Trained step      : {step}")
    if val_loss is not None:
        print(f"[*] Val loss          : {val_loss:.4f} (random baseline ~10.40)")
    print(f"[*] Device            : {device} | max_seq_len={cfg['max_seq_len']}")
    print("[*] Mode: READ-ONLY (model weights safe hain, change nahi honge)")
    print("=" * 68)
    return model, tokenizer, cfg, device


@torch.no_grad()
def generate_from_ids(model, cfg, device, prompt_ids, max_new_tokens, temperature, top_k, seed):
    """Random seed ke sath generate karta hai taake har baar alag output aaye."""
    torch.manual_seed(seed)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -cfg["max_seq_len"]:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-5)

        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_id), dim=1)

    return idx[0].tolist()


def test_random_from_val(model, tokenizer, cfg, device, count, gen_tokens, temp, top_k, seed_base):
    """val.bin se random unseen chunks uthata hai aur model ka guess asal se compare karta hai."""
    if not VAL_BIN_PATH.exists():
        print(f"[!] val.bin nahi mili: {VAL_BIN_PATH}")
        return

    val_tokens = np.memmap(str(VAL_BIN_PATH), dtype=np.uint16, mode="r")
    n = len(val_tokens)
    prompt_len = min(24, max(8, cfg["max_seq_len"] // 4))
    eot_id = tokenizer.token_to_id("<|endoftext|>") or 1

    print(f"\n[*] val.bin se {count} random unseen prompts (prompt_len={prompt_len}, gen={gen_tokens}):")

    for i in range(count):
        seed = seed_base + i * 17
        rng = random.Random(seed)
        start = rng.randint(0, max(1, n - prompt_len - gen_tokens - 2))

        prompt_ids = val_tokens[start : start + prompt_len].tolist()
        # Agar prompt mein EOT (document break) aa jaye to skip/saaf karo
        if eot_id in prompt_ids:
            cleaned = []
            for tid in prompt_ids:
                cleaned.append(tid if tid != eot_id else tokenizer.token_to_id(".") or tid)
            prompt_ids = cleaned

        truth_ids = val_tokens[start + prompt_len : start + prompt_len + gen_tokens].tolist()
        out_ids = generate_from_ids(
            model, cfg, device, prompt_ids,
            max_new_tokens=gen_tokens, temperature=temp, top_k=top_k, seed=seed
        )

        prompt_text = tokenizer.decode(prompt_ids)
        truth_text = tokenizer.decode(truth_ids)
        model_gen = tokenizer.decode(out_ids[len(prompt_ids):])

        print("-" * 68)
        print(f"[Sample {i+1}] (seed={seed})")
        print(f"  PROMPT (val se) : {prompt_text!r}")
        print(f"  ASAL (Truth)    : {truth_text!r}")
        print(f"  MODEL GUESS     : {model_gen!r}")


def interactive_loop(model, tokenizer, cfg, device, gen_tokens, temp, top_k):
    print("\nMANUAL PROMPT TEST (read-only, model safe hai):")
    print("Koi bhi text likhein aur Enter dabayein. Bohot kam prompt par model abhi random bol sakta hai.")
    print("Bahar nikalne ke liye 'exit' ya 'quit' likhein.\n")

    counter = 0
    while True:
        try:
            text = input("Aap likhein > ")
        except (EOFError, KeyboardInterrupt):
            print("\nTest band.")
            break

        if text.strip().lower() in ("exit", "quit"):
            print("Shukriya! Model ko koi nuqsan nahi hua.")
            break
        if not text.strip():
            continue

        counter += 1
        # Har baar naya random seed + thora temperature variation
        seed = random.randint(1, 10_000_000)
        cur_temp = temp if temp > 0 else round(random.uniform(0.6, 1.0), 2)

        enc = tokenizer.encode(text)
        out_ids = generate_from_ids(
            model, cfg, device, enc.ids,
            max_new_tokens=gen_tokens, temperature=cur_temp, top_k=top_k, seed=seed
        )
        only_new = out_ids[len(enc.ids):]
        full_text = tokenizer.decode(out_ids)

        print("-" * 68)
        print(f"[Manual #{counter}] seed={seed} | temp={cur_temp} | top_k={top_k}")
        print(f"  PROMPT : {text!r}")
        print(f"  NEW    : {tokenizer.decode(only_new)!r}")
        print(f"  FULL   : {full_text!r}")
        print("-" * 68)


def main():
    parser = argparse.ArgumentParser(description="Safe Model Generation Tester")
    parser.add_argument("--random", type=int, default=3, help="val.bin se kitne random samples test karne hain")
    parser.add_argument("--max-tokens", type=int, default=35, help="Kitne naye tokens generate karne hain")
    parser.add_argument("--temp", type=float, default=0.8, help="Temperature (0 = auto random har baar)")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-interactive", action="store_true", help="Sirf random test chalao, input na maango")
    args = parser.parse_args()

    model, tokenizer, cfg, device = load_model_and_tokenizer()

    if args.random > 0:
        test_random_from_val(
            model, tokenizer, cfg, device,
            count=args.random,
            gen_tokens=args.max_tokens,
            temp=args.temp,
            top_k=args.top_k,
            seed_base=args.seed,
        )

    if not args.no_interactive:
        interactive_loop(
            model, tokenizer, cfg, device,
            gen_tokens=args.max_tokens,
            temp=args.temp,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
