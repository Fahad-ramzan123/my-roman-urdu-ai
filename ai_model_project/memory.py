"""
memory.py — Persistent Long-Term Memory for TradeMind (SQLite + Hugging Face Sync)
---------------------------------------------------------------------------------
Har conversation turn aur saved fact/knowledge ko 'memory.db' me permanently save
karta hai, aur Hugging Face private repo ('memory/memory.db') par backup/restore
karta hai — taake Colab reset hone ke baad bhi AI ko pichhli baatien aur knowledge yaad rahein!
"""

import os
import re
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "memory.db"


class LongTermMemory:
    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH, hf_repo_id: str = "", hf_token: str = ""):
        self.db_path = Path(db_path)
        self.hf_repo_id = hf_repo_id or os.getenv("HF_REPO_ID", "").strip()
        self.hf_token = hf_token or os.getenv("HF_TOKEN", "").strip()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self):
        return closing(sqlite3.connect(str(self.db_path)))

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    text TEXT NOT NULL UNIQUE,
                    source TEXT DEFAULT 'user'
                )
                """
            )
            conn.commit()

    def add_message(self, role: str, content: str):
        content = (content or "").strip()
        if not content:
            return
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("INSERT INTO conversations (ts, role, content) VALUES (?, ?, ?)", (ts, role, content))
            conn.commit()

    def add_fact(self, text: str, source: str = "user") -> bool:
        text = (text or "").strip()
        if not text:
            return False
        ts = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as conn:
                conn.execute("INSERT INTO facts (ts, text, source) VALUES (?, ?, ?)", (ts, text, source))
                conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def get_recent_messages(self, limit: int = 6) -> list[tuple[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM conversations ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return list(reversed(rows))

    def get_recent_facts(self, limit: int = 10) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT text FROM facts ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [r[0] for r in reversed(rows)]

    def search_facts(self, query: str, limit: int = 3) -> list[str]:
        words = [w for w in re.findall(r"[a-zA-Z0-9_]+", (query or "").lower()) if len(w) > 2]
        if not words:
            return self.get_recent_facts(limit=limit)
        with self._connect() as conn:
            rows = conn.execute("SELECT text FROM facts ORDER BY id DESC LIMIT 300").fetchall()
        scored = []
        for (text,) in rows:
            low = text.lower()
            score = sum(1 for w in words if w in low)
            if score > 0:
                scored.append((score, text))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored[:limit]]

    def build_context_hint(self, query: str, max_chars: int = 240) -> str:
        facts = self.search_facts(query, limit=2)
        if not facts:
            return ""
        joined = " | ".join(facts)
        return joined[:max_chars]

    def stats(self) -> dict:
        with self._connect() as conn:
            n_msgs = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            n_facts = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        return {"messages": n_msgs, "facts": n_facts, "db_path": str(self.db_path)}

    def pull_from_hf(self) -> bool:
        if not self.hf_repo_id or not self.hf_token:
            return False
        try:
            from huggingface_hub import hf_hub_download
            cached = hf_hub_download(
                repo_id=self.hf_repo_id,
                filename="memory/memory.db",
                repo_type="model",
                token=self.hf_token,
            )
            shutil.copy2(cached, self.db_path)
            self._init_db()
            print(f"[MEMORY] Restored from HF ({self.stats()})")
            return True
        except Exception:
            print("[MEMORY] No remote memory.db yet (fresh memory).")
            return False

    def push_to_hf(self) -> bool:
        if not self.hf_repo_id or not self.hf_token or not self.db_path.exists():
            return False
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=self.hf_token)
            api.upload_file(
                path_or_fileobj=str(self.db_path),
                path_in_repo="memory/memory.db",
                repo_id=self.hf_repo_id,
                repo_type="model",
                commit_message=f"Sync memory.db ({self.stats()['messages']} msgs, {self.stats()['facts']} facts)",
            )
            print(f"[MEMORY] Saved to HF: {self.hf_repo_id}/memory/memory.db")
            return True
        except Exception as e:
            print(f"[MEMORY WARN] HF sync failed: {e}")
            return False
