"""
manage_models.py — Single-Script AI Model Versioning & Cloud Cleanup
--------------------------------------------------------------------
Kaam:
1. Local 'models/' folder me clean versioned AI models rakhta hai (e.g. v1_base.pt, v2_chat.pt, v3_life_trading.pt)
2. Hugging Face Private repo (Fahad1806/my-roman-urdu-ai-checkpoints) par:
   - SIRF latest 2 clean AI models (models/*.pt) rakhta hai
   - Purane raw checkpoints (last_checkpoint.pt wagera) aur 2 se purane versions clean karta hai
   - tools/scalping_engine/* models ko KABHI delete nahi karta!
3. Safety first: 'cleanup' pehle preview dikhata hai; actual delete ke liye '--apply' lagayein.

Usage examples:
  python manage_models.py status
  python manage_models.py promote --file ai_model_project/checkpoints/best_model.pt --version v1_base
  python manage_models.py promote --file ai_model_project/checkpoints/sft_best_model.pt --version v2_chat
  python manage_models.py cleanup              (preview only)
  python manage_models.py cleanup --apply      (actually delete old clutter on HF)
"""

import argparse
import getpass
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi

BASE_DIR = Path(__file__).resolve().parent
LOCAL_MODELS_DIR = BASE_DIR / "models"
MANIFEST_PATH = LOCAL_MODELS_DIR / "manifest.json"
HF_REPO_ID = "Fahad1806/my-roman-urdu-ai-checkpoints"
KEEP_LATEST_N = 2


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


def get_hf_token() -> str:
    _load_dotenv()
    t = os.getenv("HF_TOKEN", "").strip()
    if t:
        return t
    return getpass.getpass("Hugging Face WRITE Token (hidden): ").strip()


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"models": []}


def save_manifest(data: dict):
    LOCAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def cmd_status(_args):
    LOCAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 68)
    print(f"  LOCAL MODELS: {LOCAL_MODELS_DIR}")
    print("=" * 68)
    local_pts = sorted(LOCAL_MODELS_DIR.glob("*.pt"))
    if not local_pts:
        print("  (abhi koi local versioned model nahi hai)")
    for p in local_pts:
        print(f"  {p.name:35s} {p.stat().st_size / (1024*1024):7.2f} MB")

    tok = get_hf_token()
    api = HfApi(token=tok)
    info = api.repo_info(repo_id=HF_REPO_ID, repo_type="model", files_metadata=True)
    siblings = info.siblings or []
    print("\n" + "=" * 68)
    print(f"  HUGGING FACE PRIVATE REPO: {HF_REPO_ID} ({len(siblings)} files)")
    print("=" * 68)
    total_mb = 0.0
    for s in sorted(siblings, key=lambda x: x.rfilename):
        sz_mb = (s.size or 0) / (1024 * 1024)
        total_mb += sz_mb
        print(f"  {s.rfilename:52s} {sz_mb:7.2f} MB")
    print(f"  TOTAL SIZE: {total_mb / 1024:.2f} GB ({total_mb:.1f} MB)")


def cmd_promote(args):
    src = Path(args.file)
    if not src.is_absolute():
        src = BASE_DIR / src
    if not src.exists():
        raise FileNotFoundError(f"Source file nahi mili: {src}")

    version = args.version.strip()
    if not version.endswith(".pt"):
        dest_name = f"{version}.pt"
    else:
        dest_name = version
        version = version[:-3]

    LOCAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = LOCAL_MODELS_DIR / dest_name
    shutil.copy2(src, dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"[LOCAL SAVED] {dest} ({size_mb:.2f} MB)")

    manifest = load_manifest()
    manifest["models"] = [m for m in manifest["models"] if m["version"] != version]
    manifest["models"].append(
        {
            "version": version,
            "file": dest_name,
            "size_mb": round(size_mb, 2),
            "note": args.note or "",
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    save_manifest(manifest)

    if not args.no_upload:
        tok = get_hf_token()
        api = HfApi(token=tok)
        remote_path = f"models/{dest_name}"
        print(f"[HF] Uploading {dest_name} -> {HF_REPO_ID}/{remote_path} ...")
        api.upload_file(
            path_or_fileobj=str(dest),
            path_in_repo=remote_path,
            repo_id=HF_REPO_ID,
            repo_type="model",
            commit_message=f"Promote clean model {version}",
        )
        api.upload_file(
            path_or_fileobj=str(MANIFEST_PATH),
            path_in_repo="models/manifest.json",
            repo_id=HF_REPO_ID,
            repo_type="model",
            commit_message=f"Update manifest for {version}",
        )
        print(f"[HF SAVED] {remote_path}!")

    if args.cleanup_apply:
        cmd_cleanup(argparse.Namespace(apply=True, keep=args.keep, keep_legacy=False))


def cmd_cleanup(args):
    keep_n = max(1, int(args.keep))
    tok = get_hf_token()
    api = HfApi(token=tok)
    info = api.repo_info(repo_id=HF_REPO_ID, repo_type="model", files_metadata=True)
    siblings = info.siblings or []

    # 1) Protected: scalping models + manifest + README/.gitattributes
    # 2) Clean versioned AI models under models/*.pt -> keep latest keep_n
    versioned = [s for s in siblings if s.rfilename.startswith("models/") and s.rfilename.endswith(".pt")]
    versioned.sort(key=lambda s: (s.last_commit.date if getattr(s, "last_commit", None) else "", s.rfilename))

    keep_versioned = set(s.rfilename for s in versioned[-keep_n:]) if versioned else set()
    to_delete = []

    for s in siblings:
        rf = s.rfilename
        if rf.startswith("tools/scalping_engine/"):
            continue
        if rf in (".gitattributes", "README.md", "models/manifest.json"):
            continue
        if rf in keep_versioned:
            continue
        # Root raw checkpoints (last_checkpoint.pt, best_model.pt, sft_best_model.pt) ya old models/*.pt
        if rf.startswith("models/") and rf.endswith(".pt"):
            to_delete.append(s)
        elif (not args.keep_legacy) and rf.endswith(".pt"):
            to_delete.append(s)

    print("=" * 68)
    print(f"  CLEANUP PLAN (keep latest {keep_n} clean models under models/*.pt)")
    print("=" * 68)
    print(f"  Keeping clean models: {sorted(keep_versioned) or '(none yet!)'}")
    if not to_delete:
        print("  [OK] Repo pehle hi bilkul saaf hai — kuch delete karne wala nahi!")
        return

    reclaim_mb = 0.0
    print("\n  Files to DELETE from Hugging Face Private Repo:")
    for s in to_delete:
        mb = (s.size or 0) / (1024 * 1024)
        reclaim_mb += mb
        print(f"    - {s.rfilename:48s} ({mb:7.2f} MB)")
    print(f"  Space to free: {reclaim_mb / 1024:.2f} GB ({reclaim_mb:.1f} MB)")

    if not args.apply:
        print("\n  [DRY-RUN] Abhi kuch delete NAHI hua. Asal me delete karne ke liye '--apply' lagayein.")
        return

    for s in to_delete:
        api.delete_file(
            path_in_repo=s.rfilename,
            repo_id=HF_REPO_ID,
            repo_type="model",
            commit_message=f"Cleanup old checkpoint/model: {s.rfilename}",
        )
        print(f"    [DELETED] {s.rfilename}")

    print("\n[SUCCESS] Hugging Face private repo saaf ho gaya!")


def main():
    parser = argparse.ArgumentParser(description="Manage versioned AI models & clean HF private storage")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Local aur HF models ki list + sizes dekhein")
    p_st.set_defaults(func=cmd_status)

    p_pr = sub.add_parser("promote", help="Clean model ko models/ me version de kar save & upload karein")
    p_pr.add_argument("--file", required=True, help="Local .pt file path")
    p_pr.add_argument("--version", required=True, help="Version name, e.g. v1_base, v2_chat, v3_life_trading")
    p_pr.add_argument("--note", default="", help="Short description")
    p_pr.add_argument("--no-upload", action="store_true", help="Sirf local save karein, HF upload skip karein")
    p_pr.add_argument("--keep", type=int, default=KEEP_LATEST_N)
    p_pr.add_argument("--cleanup-apply", action="store_true", help="Upload ke baad purane checkpoints bhi delete kar dein")
    p_pr.set_defaults(func=cmd_promote)

    p_cl = sub.add_parser("cleanup", help="HF se purane checkpoints & extra versions clean karein")
    p_cl.add_argument("--keep", type=int, default=KEEP_LATEST_N, help="Kitne latest clean models rakhne hain (default 2)")
    p_cl.add_argument("--keep-legacy", action="store_true", help="Root *.pt checkpoints ko mat chhedo")
    p_cl.add_argument("--apply", action="store_true", help="Asal me delete karein (bina iske sirf preview)")
    p_cl.set_defaults(func=cmd_cleanup)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
