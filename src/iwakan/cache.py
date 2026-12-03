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

    def stats(self) -> dict:
        """件数、ファイルの大きさ、いちばん古い・新しい保存時刻 (UNIX 時刻)。"""
        with self._lock, closing(self._con.cursor()) as cur:
            n, oldest, newest = cur.execute("SELECT COUNT(*), MIN(created), MAX(created) FROM responses").fetchone()
        size = sum(p.stat().st_size for p in self.path.parent.glob(self.path.name + "*") if p.is_file())
        return {"path": str(self.path), "entries": n, "bytes": size, "oldest": oldest, "newest": newest}

    def prune(self, *, older_than: float | None = None, max_entries: int | None = None,
              dry_run: bool = False, vacuum: bool = False) -> int:
        """古い応答を消して、消した件数を返す。

        older_than: 保存してからこの秒数より経ったものを消す。max_entries: 新しい順にこの件数だけ残す。
        保存した時刻で判断する (キャッシュを読んでも時刻は更新しない)。
        """
        if older_than is None and max_entries is None:
            raise ValueError("older_than か max_entries を指定してください")
        where, args = [], []
        if older_than is not None:
            where.append("created < ?")
            args.append(time.time() - older_than)
        if max_entries is not None:
            where.append("key NOT IN (SELECT key FROM responses ORDER BY created DESC, key LIMIT ?)")
            args.append(max(0, int(max_entries)))
        cond = " OR ".join(where)
        with self._lock:
            with closing(self._con.cursor()) as cur:
                n = cur.execute(f"SELECT COUNT(*) FROM responses WHERE {cond}", args).fetchone()[0]
            if dry_run or not n:
                return n
            with self._con:
                self._con.execute(f"DELETE FROM responses WHERE {cond}", args)
            if vacuum:
                self._con.execute("VACUUM")
        return n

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
