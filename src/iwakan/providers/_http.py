"""標準ライブラリだけで書いた HTTP 呼び出しと、JSON の読み取り。"""
from __future__ import annotations

import http.client
import io
import json
import os
import random
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

USER_AGENT = "iwakan/0.1"
# 429 で待つ時間の上限 (秒)。サーバーがこれより長く待てと言っても、ここで打ち切って送り直す
RETRY_AFTER_CAP = 60.0
# 429 を受けたら、同じホストへの呼び出しは全スレッドでこの時刻まで待つ (並列の呼び出しが制限に突っ込み続けないように)
_host_wait: dict[str, float] = {}
_host_wait_lock = threading.Lock()


def _host(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc


def _wait_for_host(host: str) -> None:
    with _host_wait_lock:
        until = _host_wait.get(host, 0.0)
    delay = until - time.monotonic()
    if delay > 0:
        time.sleep(delay)


def _hold_host(host: str, seconds: float) -> None:
    with _host_wait_lock:
        _host_wait[host] = max(_host_wait.get(host, 0.0), time.monotonic() + seconds)


# ---------- 接続の再利用 (Keep-Alive) ----------
# ホストごとに、使い終わった接続を POOL_MAX 本まで取っておき、次の呼び出しで使い回す (TLS の握手を省く)。
# プロキシを通す接続先は、従来どおり urllib.request.urlopen で送る。IWAKAN_KEEP_ALIVE=0 で使わない
POOL_MAX = 8
_pool: dict[tuple[str, str, int], list[http.client.HTTPConnection]] = {}
_pool_lock = threading.Lock()
_ssl_context: ssl.SSLContext | None = None
_STALE = (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def _uses_proxy(parts: urllib.parse.SplitResult) -> bool:
    proxy = urllib.request.getproxies().get(parts.scheme)
    return bool(proxy) and not urllib.request.proxy_bypass(parts.hostname or "")


def _open(req: urllib.request.Request, timeout: float):
    """urlopen と同じ約束で送る: 応答本文を read() できるものを返し、400 以上は urllib.error.HTTPError にする。"""
    parts = urllib.parse.urlsplit(req.full_url)
    if (
        parts.scheme not in ("http", "https")
        or os.environ.get("IWAKAN_KEEP_ALIVE", "1") == "0"
        or _uses_proxy(parts)
    ):
        return urllib.request.urlopen(req, timeout=timeout)
    return _pooled(parts, req, timeout)


def _new_connection(key: tuple[str, str, int], timeout: float) -> http.client.HTTPConnection:
    global _ssl_context
    scheme, host, port = key
    if scheme == "https":
        if _ssl_context is None:
            _ssl_context = ssl.create_default_context()
        return http.client.HTTPSConnection(host, port, timeout=timeout, context=_ssl_context)
    return http.client.HTTPConnection(host, port, timeout=timeout)


def _pooled(parts: urllib.parse.SplitResult, req: urllib.request.Request, timeout: float):
    key = (parts.scheme, parts.hostname or "", parts.port or (443 if parts.scheme == "https" else 80))
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    headers = dict(req.header_items())
    headers.setdefault("Host", parts.netloc)
    with _pool_lock:
        idle = _pool.get(key)
        conn = idle.pop() if idle else None
    reused = conn is not None
    while True:
        if conn is None:
            conn = _new_connection(key, timeout)
        elif conn.sock is not None:
            conn.sock.settimeout(timeout)
        try:
            conn.request("POST", path, body=req.data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
        except _STALE:
            conn.close()
            if reused:  # 相手が閉じていた古い接続 → 新しい接続で1回だけ送り直す
                conn, reused = None, False
                continue
            raise
        except OSError as e:
            conn.close()
            if isinstance(e, (TimeoutError, ConnectionError)):
                raise
            raise urllib.error.URLError(e) from e
        except http.client.HTTPException:
            conn.close()
            raise
        break
    if resp.will_close:
        conn.close()
    else:
        with _pool_lock:
            idle = _pool.setdefault(key, [])
            if len(idle) < POOL_MAX:
                idle.append(conn)
                conn = None
        if conn is not None:
            conn.close()
    if resp.status >= 400:
        raise urllib.error.HTTPError(req.full_url, resp.status, resp.reason, resp.headers, io.BytesIO(raw))
    return io.BytesIO(raw)


def close_idle() -> None:
    """取っておいた接続をすべて閉じる。"""
    with _pool_lock:
        conns = [c for idle in _pool.values() for c in idle]
        _pool.clear()
    for c in conns:
        c.close()


_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


class ProviderError(Exception):
    """ジャッジの呼び出しの失敗。Judge はこれを JudgeError に変えて、その文だけをエラーにする。"""


class HTTPError(ProviderError):
    def __init__(self, status: int, body: str, url: str):
        self.status = status
        self.body = body
        self.url = url
        super().__init__(f"HTTP {status} ({url}): {body[:500]}")


def _backoff(attempt: int) -> float:
    return min(30.0, 2**attempt + random.random())


def retry_wait(status: int, headers, body: str, attempt: int) -> float:
    """再試行までの待ち時間。429 では Retry-After (秒か日時) か本文の retryDelay を尊重する (上限 RETRY_AFTER_CAP)。"""
    if status == 429:
        wait = None
        value = (headers.get("Retry-After") if headers is not None else None) or ""
        value = value.strip()
        if value:
            try:
                wait = float(value)
            except ValueError:
                try:
                    from email.utils import parsedate_to_datetime

                    wait = parsedate_to_datetime(value).timestamp() - time.time()
                except (TypeError, ValueError, IndexError, OverflowError):
                    wait = None
        if wait is None:
            m = _RETRY_DELAY_RE.search(body or "")
            if m:
                wait = float(m.group(1))
        if wait is not None:
            return max(0.0, min(RETRY_AFTER_CAP, wait))
    return _backoff(attempt)


def post_json(
    url: str,
    body: dict,
    headers: dict | None = None,
    *,
    timeout: float = 120.0,
    retries: int = 3,
) -> dict:
    """JSON を POST して JSON を返す。429・5xx・接続エラーは指数バックオフで再試行する。

    429 でサーバーが待ち時間 (Retry-After、または Gemini の retryDelay) を示したときは、それに従う (上限 RETRY_AFTER_CAP 秒)。
    429 の待ちは同じホストへのほかの呼び出しにも共有し、待ち終わるまで送らない。

    再試行しても通らない接続エラーと、JSON として読めない応答は ProviderError にする。
    """
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    hdrs.update(headers or {})
    attempt = 0
    host = _host(url)
    while True:
        _wait_for_host(host)
        req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
        try:
            with _open(req, timeout) as resp:
                raw = resp.read()
            try:
                out = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                raise ProviderError(f"応答が JSON ではありません ({url}): {raw[:200]!r}") from e
            if not isinstance(out, dict):
                raise ProviderError(f"応答が JSON オブジェクトではありません ({url}): {str(out)[:200]}")
            return out
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf-8", "replace")
            if (e.code == 429 or e.code >= 500) and attempt < retries:
                attempt += 1
                wait = retry_wait(e.code, e.headers, text, attempt)
                if e.code == 429:
                    _hold_host(host, wait)
                    _wait_for_host(host)
                else:
                    time.sleep(wait)
                continue
            raise HTTPError(e.code, text, url) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
            if attempt < retries:
                attempt += 1
                time.sleep(_backoff(attempt))
                continue
            raise ProviderError(f"接続できませんでした ({url}): {getattr(e, 'reason', e)}") from e


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


def parse_json_lenient(text: str) -> Any:
    """コードフェンスや前後の文を許して JSON を読む。読めなければ ValueError。"""
    s = text.strip()
    s = _FENCE_RE.sub("", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(s[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError("JSON として読めませんでした")
