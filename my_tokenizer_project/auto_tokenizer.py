"""
auto_tokenizer.py - Automatic Resumable Low-RAM Tokenizer (uint16 shards)
Windows file-lock safe (retry logic ke sath)
"""
import argparse
import array
import json
import os
import shutil
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path
from tokenizers import Tokenizer

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
TOKENIZER_PATH = BASE_DIR / "my_custom_tokenizer.json"
CHUNK_LINES = 1000
VAL_HASH_MOD = 20
WATCH_INTERVAL = 15


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_replace(src: Path, dst: Path):
    """Windows par antivirus/indexer ki wajah se os.replace fail ho to retry karo."""
    last_err = None
    for attempt in range(10):
        try:
            os.replace(str(src), str(dst))
            return
        except PermissionError as e:
            last_err = e
            time.sleep(0.5 * (attempt + 1))  # 0.5s, 1s, 1.5s ... 5s tak
    # Agar 10 retries ke baad bhi fail ho to shutil.move try karo
    try:
        shutil.move(str(src), str(dst))
    except Exception:
        raise last_err


def atomic_write_json(path: Path, data: dict):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    safe_replace(tmp, path)


class AutoTokenizer:
    def __init__(self, input_dir: Path, output_dir: Path, tokenizer_path: Path):
        self.input_dir = input_dir.resolve()
        self.output_dir = output_dir.resolve()
        self.tokenizer_path = tokenizer_path.resolve()

        if not self.tokenizer_path.exists():
            raise FileNotFoundError(f"Tokenizer nahi mila: {self.tokenizer_path}")
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.vocab_size = self.tokenizer.get_vocab_size()
        self.eot_id = self.tokenizer.token_to_id("<|endoftext|>")
        if self.eot_id is None:
            raise ValueError("<|endoftext|> token tokenizer mein nahi mila.")
        if self.vocab_size > 65535:
            raise ValueError(f"Vocab size {self.vocab_size} uint16 se bara hai.")

        self.state_path = self.output_dir / "_auto_tokenize_state.json"
        self.manifest_path = self.output_dir / "manifest.json"
        self.log_path = self.output_dir / "_auto_tokenize.log"
        self.state = self._load_state()

    def log(self, msg: str):
        line = f"[{now_str()}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + chr(10))

    def _load_state(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"files": {}, "in_progress": None}

    def _save_state(self):
        atomic_write_json(self.state_path, self.state)

    def _split_for(self, filename: str) -> str:
        return "val" if (zlib.crc32(filename.encode("utf-8")) % VAL_HASH_MOD == 0) else "train"

    def _free_gb(self) -> float:
        return shutil.disk_usage(self.output_dir).free / (1024 ** 3)

    def _update_manifest(self):
        train_shards, val_shards = [], []
        train_tokens, val_tokens = 0, 0
        for src, info in sorted(self.state["files"].items()):
            if info.get("status") != "done":
                continue
            if info["split"] == "val":
                val_shards.append(info["bin_file"])
                val_tokens += info["tokens"]
            else:
                train_shards.append(info["bin_file"])
                train_tokens += info["tokens"]
        manifest = {
            "vocab_size": self.vocab_size,
            "eot_id": self.eot_id,
            "dtype": "uint16",
            "train_shards": train_shards,
            "val_shards": val_shards,
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "total_tokens": train_tokens + val_tokens,
            "updated_at": now_str(),
        }
        atomic_write_json(self.manifest_path, manifest)
        return manifest

    def process_file(self, txt_path: Path) -> bool:
        fname = txt_path.name
        if self.state["files"].get(fname, {}).get("status") == "done":
            return False

        split = self._split_for(fname)
        stem = txt_path.stem
        bin_name = f"{split}_{stem}.bin"
        final_bin = self.output_dir / bin_name
        part_bin = self.output_dir / f"{bin_name}.part"

        if final_bin.exists() and final_bin.stat().st_size > 0:
            tokens = final_bin.stat().st_size // 2
            self.state["files"][fname] = {
                "status": "done", "split": split, "bin_file": bin_name,
                "tokens": tokens, "bytes": final_bin.stat().st_size,
                "source_bytes": txt_path.stat().st_size,
            }
            self._save_state()
            self._update_manifest()
            self.log(f"[=] Recovered existing bin: {bin_name}")
            return True

        src_gb = txt_path.stat().st_size / (1024 ** 3)
        need_free = max(0.5, src_gb * 1.2)
        if self._free_gb() < need_free:
            self.log(f"[!] Disk space kam hai ({self._free_gb():.2f} GB free, zaroorat ~{need_free:.2f} GB).")
            return False

        prog = self.state.get("in_progress")
        if prog and prog.get("source") == fname and part_bin.exists():
            last_line_done = int(prog.get("last_line_done", 0))
            tokens_written = int(prog.get("tokens_written", 0))
            expected_bytes = tokens_written * 2
            with open(part_bin, "r+b") as f:
                f.truncate(expected_bytes)
                f.seek(expected_bytes)
            self.log(f"[+] Resume {fname}: line {last_line_done:,}, tokens {tokens_written:,}")
        else:
            last_line_done = 0
            tokens_written = 0
            part_bin.unlink(missing_ok=True)
            part_bin.touch()
            self.state["in_progress"] = {
                "source": fname, "split": split, "part_bin": part_bin.name,
                "last_line_done": 0, "tokens_written": 0,
            }
            self._save_state()

        self.log(f"[*] Tokenize shuru: {fname} -> {bin_name} (split={split})")
        t0 = time.time()

        with open(txt_path, "r", encoding="utf-8", errors="ignore") as fin, \
                open(part_bin, "ab") as fout:

            skipped = 0
            while skipped < last_line_done:
                if fin.readline() == "":
                    break
                skipped += 1
            lines_done = skipped

            buffer = []

            def flush_buffer():
                nonlocal tokens_written, lines_done
                if not buffer:
                    return
                encodings = self.tokenizer.encode_batch(buffer)
                ids_arr = array.array("H")
                for enc in encodings:
                    ids_arr.extend(enc.ids)
                    ids_arr.append(self.eot_id)
                ids_arr.tofile(fout)
                fout.flush()
                tokens_written += len(ids_arr)
                lines_done += len(buffer)
                buffer.clear()

                self.state["in_progress"] = {
                    "source": fname, "split": split, "part_bin": part_bin.name,
                    "last_line_done": lines_done, "tokens_written": tokens_written,
                }
                self._save_state()

            for line in fin:
                text = line.strip()
                lines_done += 1
                if text:
                    buffer.append(text)
                if len(buffer) >= CHUNK_LINES:
                    chunk_len = len(buffer)
                    lines_done -= chunk_len
                    flush_buffer()

            flush_buffer()

        safe_replace(part_bin, final_bin)
        bytes_size = final_bin.stat().st_size
        self.state["files"][fname] = {
            "status": "done", "split": split, "bin_file": bin_name,
            "tokens": tokens_written, "bytes": bytes_size,
            "source_bytes": txt_path.stat().st_size,
        }
        self.state["in_progress"] = None
        self._save_state()
        manifest = self._update_manifest()
        dt = time.time() - t0
        self.log(
            f"[+] Done: {bin_name} | tokens={tokens_written:,} | "
            f"total={manifest['total_tokens']/1e6:.1f}M | {dt:.1f}s"
        )
        return True

    def scan_once(self):
        files = sorted([p for p in self.input_dir.glob("*.txt") if p.is_file()])
        if not files:
            return 0
        processed = 0
        for p in files:
            if self.state["files"].get(p.name, {}).get("status") == "done":
                continue
            ok = self.process_file(p)
            if ok:
                processed += 1
            else:
                break
        return processed


def main():
    parser = argparse.ArgumentParser(description="Automatic Resumable Tokenizer")
    parser.add_argument("--input-dir", default=str(BASE_DIR / "incoming_text"))
    parser.add_argument("--output-dir", default=str(BASE_DIR / "tokenized_large"))
    parser.add_argument("--tokenizer", default=str(TOKENIZER_PATH))
    parser.add_argument("--watch", action="store_true", help="Folder ko continuously watch karo")
    args = parser.parse_args()

    worker = AutoTokenizer(Path(args.input_dir), Path(args.output_dir), Path(args.tokenizer))
    worker.log(f"AutoTokenizer start | input={worker.input_dir} | output={worker.output_dir}")

    if args.watch:
        worker.log(f"WATCH MODE ON: har {WATCH_INTERVAL} sec check hoga. Rokne ke liye Ctrl+C.")
        while True:
            try:
                n = worker.scan_once()
                if n == 0:
                    time.sleep(WATCH_INTERVAL)
            except KeyboardInterrupt:
                worker.log("Watch mode band kiya gaya.")
                break
    else:
        worker.scan_once()
        worker.log("Scan mukammal.")


if __name__ == "__main__":
    main()
