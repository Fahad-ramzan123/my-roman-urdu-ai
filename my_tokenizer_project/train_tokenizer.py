# train_tokenizer.py
"""Train tokenizer on balanced corpus and save my_custom_tokenizer.json."""

import sys
from pathlib import Path
from build_tokenizer import build_untrained_tokenizer, build_trainer
from tokenizer_config import TOKENIZER_JSON, CORPUS_DIR

MAX_LINES_PER_FILE = 25000


def iter_corpus(corpus_dir: str):
    corpus_path = Path(corpus_dir)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus folder nahi mila: {corpus_dir}")

    txt_files = sorted(corpus_path.glob("**/*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"Corpus mein koi .txt file nahi mili: {corpus_dir}")

    for txt_file in txt_files:
        print(f"    [*] Padh rahe hain: {txt_file.name}")
        count = 0
        with open(txt_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # chr(10) newline character ke liye safe tareeqa hai
                yield line + chr(10)
                count += 1
                if count >= MAX_LINES_PER_FILE:
                    break


def train_tokenizer(corpus_dir: str = CORPUS_DIR, output_path: str = TOKENIZER_JSON):
    print(f"[*] Tokenizer training shuru: {corpus_dir}")
    tokenizer = build_untrained_tokenizer()
    trainer = build_trainer()
    tokenizer.train_from_iterator(iter_corpus(corpus_dir), trainer=trainer)
    tokenizer.save(output_path)
    print(f"[+] Tokenizer save ho gaya: {output_path}")
    return tokenizer


if __name__ == "__main__":
    corpus = sys.argv[1] if len(sys.argv) > 1 else CORPUS_DIR
    train_tokenizer(corpus_dir=corpus)
