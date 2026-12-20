r"""
download_models.py
------------------
Hugging Face private repo (Fahad1806/my-roman-urdu-ai-checkpoints) se
trained models apne PC (G:\AI project) par download karta hai:

  1. ai_model_project/checkpoints/best_model.pt         (~403 MB, sweet_100m!)
  2. tools/scalping_engine/models/*.joblib              (~3-4 MB each, 8 models!)
  3. tools/scalping_engine/models/*_metrics.json        (backtest reports!)

Note: Slow internet bachane ke liye 1.21 GB wala 'last_checkpoint.pt' (optimizer state)
by default SKIP hota hai. Agar woh bhi chahiye to:
  python download_models.py --include-resume
"""

import argparse
import getpass
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

BASE_DIR = Path(__file__).resolve().parent
HF_REPO_ID = "Fahad1806/my-roman-urdu-ai-checkpoints"

AI_CKPT_DIR = BASE_DIR / "ai_model_project" / "checkpoints"
SCALP_MODELS_DIR = BASE_DIR / "tools" / "scalping_engine" / "models"


def _load_dotenv():
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def get_token() -> str:
    _load_dotenv()
    t = os.getenv("HF_TOKEN", "").strip()
    if t:
        return t
    return getpass.getpass("Hugging Face Read/Write Token (hidden): ").strip()


def download_file_to(repo_file: str, dest_path: Path, token: str):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading {repo_file} ...")
    cached = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=repo_file,
        repo_type="model",
        token=token,
    )
    shutil.copy2(cached, dest_path)
    mb = dest_path.stat().st_size / (1024 * 1024)
    print(f"    [OK] Saved -> {dest_path} ({mb:.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Download trained AI & scalping models to PC")
    parser.add_argument("--scalp-only", action="store_true", help="Sirf chhote scalping models download karein (~30 MB)")
    parser.add_argument("--ai-only", action="store_true", help="Sirf sweet_100m best_model.pt download karein (~403 MB)")
    parser.add_argument("--include-resume", action="store_true", help="1.21 GB last_checkpoint.pt bhi download karein")
    args = parser.parse_args()

    token = get_token()
    if not token:
        raise ValueError("HF Token khali hai!")

    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=HF_REPO_ID, repo_type="model")
    print("=" * 68)
    print(f"  Remote Repo: {HF_REPO_ID} ({len(files)} files total)")
    print("=" * 68)

    if not args.scalp_only:
        for fname in ("sft_best_model.pt", "best_model.pt"):
            if fname in files:
                download_file_to(fname, AI_CKPT_DIR / fname, token)
            else:
                print(f"[WARN] {fname} repo me nahi mila!")
        if args.include_resume and "last_checkpoint.pt" in files:
            download_file_to("last_checkpoint.pt", AI_CKPT_DIR / "last_checkpoint.pt", token)

    if not args.ai_only:
        scalp_files = sorted(f for f in files if f.startswith("tools/scalping_engine/"))
        print(f"\n[*] Found {len(scalp_files)} scalping artifacts:")
        for rf in scalp_files:
            fname = Path(rf).name
            download_file_to(rf, SCALP_MODELS_DIR / fname, token)

    print("\n" + "=" * 68)
    print("[SUCCESS] Saare selected models PC par aa gaye!")
    print(f"  AI Model        : {AI_CKPT_DIR}")
    print(f"  Scalping Models : {SCALP_MODELS_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    main()
