"""標準ライブラリだけで書いた HTTP 呼び出しと、JSON の読み取り。"""
from __future__ import annotations

import http.client
import json
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any

USER_AGENT = "iwakan/0.1"


class ProviderError(Exception):
    """ジャッジの呼び出しの失敗。Judge はこれを JudgeError に変えて、その文だけをエラーにする。"""


class HTTPError(ProviderError):
    def __init__(self, status: int, body: str, url: str):
        self.status = status
        self.body = body
        self.url = url
        super().__init__(f"HTTP {status} ({url}): {body[:500]}")


def post_json(
    url: str,
    body: dict,
    headers: dict | None = None,
    *,
    timeout: float = 120.0,
    retries: int = 3,
) -> dict:
    """JSON を POST して JSON を返す。429・5xx・接続エラーは指数バックオフで再試行する。

    再試行しても通らない接続エラーと、JSON として読めない応答は ProviderError にする。
    """
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    hdrs.update(headers or {})
    attempt = 0
    while True:
        req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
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
                time.sleep(min(30.0, 2**attempt + random.random()))
                continue
            raise HTTPError(e.code, text, url) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
            if attempt < retries:
                attempt += 1
                time.sleep(min(30.0, 2**attempt + random.random()))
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
