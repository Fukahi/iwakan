"""SQLite のキャッシュ。

キーは「送ったメッセージとスキーマ・本文・context・分類表・プロンプトのバージョン・モデル・パラメータ」のハッシュ。
保存先は ~/.cache/iwakan/ (XDG_CACHE_HOME、または IWAKAN_CACHE_DIR で変更できる)。
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any


def default_cache_dir() -> Path:
    if os.environ.get("IWAKAN_CACHE_DIR"):
        return Path(os.environ["IWAKAN_CACHE_DIR"])
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "iwakan"


def make_key(**parts: Any) -> str:
    blob = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Cache:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_cache_dir() / "cache.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # 接続は1本を使い回す (呼び出しごとに開け閉めしない)。スレッド間の排他は self._lock で取る
        self._con = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        with self._lock:
            try:
                self._con.execute("PRAGMA journal_mode=WAL")  # 複数のプロセスから同時に使えるように
            except sqlite3.DatabaseError:
                pass  # WAL を使えないファイルシステムでは既定のまま
            with self._con:
                self._con.execute(
                    "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL, created REAL NOT NULL)"
                )

    def get(self, key: str) -> Any | None:
        with self._lock, closing(self._con.cursor()) as cur:
            row = cur.execute("SELECT value FROM responses WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: Any) -> None:
        blob = json.dumps(value, ensure_ascii=False)
        with self._lock, self._con:
            self._con.execute(
                "INSERT OR REPLACE INTO responses (key, value, created) VALUES (?, ?, ?)",
                (key, blob, time.time()),
            )

    def close(self) -> None:
        with self._lock:
            self._con.close()


class NullCache:
    """--no-cache 用。何も保存しない。"""

    def get(self, key: str) -> None:
        return None

    def set(self, key: str, value: Any) -> None:
        return None

    def close(self) -> None:
        return None
