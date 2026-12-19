"""
prepare_training_data.py
Step 2: Corpus (.txt) ko tokenizer se encode kar ke fast uint16 binary files
(train.bin / val.bin) mein pack karta hai.

- Sirf Python standard library + 'tokenizers' use karta hai (koi bhaari package nahi)
- Resume support: beech mein ruk jaye to dobara chalane par wahin se shuru hota hai
- Har file ke aakhir mein <|endoftext|> (ID 1) lagata hai
"""
import array
import json
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer

# Windows console UTF-8
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus"
TOKENIZER_JSON = BASE_DIR / "my_custom_tokenizer.json"
OUT_DIR = BASE_DIR / "tokenized_data"
STATE_FILE = OUT_DIR / ".pack_state.json"

CHUNK_LINES = 2000          # Ek baar mein itni lines encode karega
VAL_EVERY_N_FILE = 20       # Har 20 files mein se 1 file validation ke liye


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(state: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def pack_corpus():
    if not TOKENIZER_JSON.exists():
        print(f"[!] Tokenizer file nahi mili: {TOKENIZER_JSON}")
        sys.exit(1)
    if not CORPUS_DIR.exists():
        print(f"[!] Corpus folder nahi mila: {CORPUS_DIR}")
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))
    eot_id = tokenizer.token_to_id("<|endoftext|>")
    vocab_size = tokenizer.get_vocab_size()

    if vocab_size > 65535:
        print(f"[!] Vocab size {vocab_size} uint16 se bara hai! uint32 use karna parega.")
        sys.exit(1)

    txt_files = sorted(CORPUS_DIR.glob("*.txt"))
    if not txt_files:
        print("[!] corpus/ mein koi .txt file nahi mili.")
        sys.exit(1)

    print(f"[*] Total corpus files: {len(txt_files)}")
    print(f"[*] Vocab size: {vocab_size} (uint16 safe: YES)")
    print(f"[*] <|endoftext|> ID: {eot_id}\n")

    state = load_state()
    state.setdefault("done_files", [])
    state.setdefault("train_tokens", 0)
    state.setdefault("val_tokens", 0)
    save_state(state)

    train_bin = OUT_DIR / "train.bin"
    val_bin = OUT_DIR / "val.bin"

    # Agar pehle se part files hain to append mode, warna naya
    train_mode = "ab" if train_bin.exists() and len(state["done_files"]) > 0 else "wb"
    val_mode = "ab" if val_bin.exists() and len(state["done_files"]) > 0 else "wb"

    with open(train_bin, train_mode) as ftrain, open(val_bin, val_mode) as fval:
        for idx, txt_file in enumerate(txt_files):
            if txt_file.name in state["done_files"]:
                print(f"    [=] Skip (pehle ho chuki): {txt_file.name}")
                continue

            is_val = (idx % VAL_EVERY_N_FILE == 0)
            target_file = fval if is_val else ftrain
            split_name = "VAL" if is_val else "TRAIN"
            print(f"[*] [{split_name}] Process ho rahi hai: {txt_file.name} ...")
            t0 = time.time()

            file_tokens = 0
            with open(txt_file, "r", encoding="utf-8", errors="ignore") as fin:
                buffer = []
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    buffer.append(line)
                    if len(buffer) >= CHUNK_LINES:
                        encodings = tokenizer.encode_batch(buffer)
                        ids_arr = array.array("H")
                        for enc in encodings:
                            ids_arr.extend(enc.ids)
                            ids_arr.append(eot_id)
                        ids_arr.tofile(target_file)
                        file_tokens += len(ids_arr)
                        buffer.clear()

                if buffer:
                    encodings = tokenizer.encode_batch(buffer)
                    ids_arr = array.array("H")
                    for enc in encodings:
                        ids_arr.extend(enc.ids)
                        ids_arr.append(eot_id)
                    ids_arr.tofile(target_file)
                    file_tokens += len(ids_arr)

            if is_val:
                state["val_tokens"] += file_tokens
            else:
                state["train_tokens"] += file_tokens

            state["done_files"].append(txt_file.name)
            save_state(state)

            dt = time.time() - t0
            print(f"    [+] Done: {txt_file.name} -> {file_tokens:,} tokens ({dt:.1f}s)")

    # Metadata save karein
    meta = {
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "eot_id": eot_id,
        "train_tokens": state["train_tokens"],
        "val_tokens": state["val_tokens"],
        "total_tokens": state["train_tokens"] + state["val_tokens"],
        "train_bin": "tokenized_data/train.bin",
        "val_bin": "tokenized_data/val.bin",
        "tokenizer_json": "my_custom_tokenizer.json",
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n" + "=" * 65)
    print("[SUCCESS] Dataset packing mukammal!")
    print(f"  Train tokens : {state['train_tokens']:,}")
    print(f"  Val tokens   : {state['val_tokens']:,}")
    print(f"  Total tokens : {meta['total_tokens']:,}")
    print(f"  Train size   : {train_bin.stat().st_size / (1024*1024):.2f} MB")
    print(f"  Val size     : {val_bin.stat().st_size / (1024*1024):.2f} MB")
    print(f"  Meta file    : {OUT_DIR / 'meta.json'}")
    print("=" * 65)


if __name__ == "__main__":
    try:
        pack_corpus()
    except KeyboardInterrupt:
        print("\n[!] Interrupted! Progress saved. Dobara 'python prepare_training_data.py' chalayein.")
