"""Gemini API (generateContent) のアダプター。

構造化出力には responseMimeType と responseSchema を使う。
seed を受け付けないときは外して送り直す。

思考レベルはモデル名の末尾で指定する (例: gemini-4-neon-medium → モデル gemini-4-neon、thinkingLevel "medium")。
思考レベルを指定したときは temperature と seed を送らない (Gemini 4 系は思考レベルで制御するため)。

明示的なコンテキストキャッシュ: 同じ指示と例 (本文より前の部分) で CONTEXT_CACHE_AFTER 回目の呼び出しになったら、
その部分を cachedContents に TTL 付きで保存し、以後は本文だけを送る。作れなかったとき・使えなかったときは
黙って従来どおり全文を送る。環境変数 IWAKAN_GEMINI_CONTEXT_CACHE=0 で使わない。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time

from . import _http
from .base import Messages, Provider, ProviderError, record_usage, strip_unsupported_for_gemini
from .base import _count as _n

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")
DEFAULT_TIMEOUT = 120.0
THINKING_TIMEOUT = 300.0
CONTEXT_CACHE_AFTER = 5  # 同じ前置き部分でこの回数目の呼び出しのときに作る
CONTEXT_CACHE_TTL = 600  # 秒
_LEVEL_RE = re.compile(r"^(gemini-.+?)-(" + "|".join(THINKING_LEVELS) + r")$")


def split_thinking_level(model: str) -> tuple[str, str | None]:
    """"gemini-4-neon-xhigh" → ("gemini-4-neon", "xhigh")。末尾が思考レベルでなければそのまま。"""
    m = _LEVEL_RE.match(model)
    return (m.group(1), m.group(2)) if m else (model, None)


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self, model: str, *, api_key: str | None = None, seed: int = 0, timeout: float | None = None,
                 api_base: str | None = None):
        self.model, self.thinking_level = split_thinking_level(model)
        # 思考中は応答が1バイトも返らないので、思考レベルを指定したときは待ち時間を長くする
        if timeout is None:
            timeout = THINKING_TIMEOUT if self.thinking_level else DEFAULT_TIMEOUT
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY が設定されていません")
        self.seed = seed
        self.timeout = timeout
        self.api_base = (api_base or API_BASE).rstrip("/")
        self._use_seed = True
        self.context_cache = os.environ.get("IWAKAN_GEMINI_CONTEXT_CACHE", "1") != "0"
        self._cc_lock = threading.Lock()
        self._cc_count: dict[str, int] = {}
        self._cc_name: dict[str, tuple[str, float]] = {}  # キー → (名前, 期限)
        self._cc_off: set[str] = set()  # 作れなかった・使えなかった前置き

    @property
    def params(self) -> dict:
        if self.thinking_level:
            return {"thinking_level": self.thinking_level}
        return {"temperature": 0, "seed": self.seed}

    @property
    def effective_params(self) -> dict:
        if self.thinking_level:
            return {"thinking_level": self.thinking_level}
        return {"temperature": 0, **({"seed": self.seed} if self._use_seed else {})}

    @property
    def label(self) -> str:
        return f"{self.name}:{self.model}" + (f"-{self.thinking_level}" if self.thinking_level else "")

    def build_body(self, messages: Messages, schema: dict, *, seed: bool = True) -> dict:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
            if m["role"] != "system"
        ]
        cfg: dict = {
            "responseMimeType": "application/json",
            "responseSchema": strip_unsupported_for_gemini(schema),
        }
        if self.thinking_level:
            cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        else:
            cfg["temperature"] = 0
            if seed:
                cfg["seed"] = self.seed
        body: dict = {"contents": contents, "generationConfig": cfg}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    def _post(self, body: dict) -> dict:
        url = f"{self.api_base}/models/{self.model}:generateContent"
        data = _http.post_json(url, body, {"x-goog-api-key": self.api_key}, timeout=self.timeout)
        u = data.get("usageMetadata") if isinstance(data, dict) else None
        if isinstance(u, dict):
            thoughts = _n(u.get("thoughtsTokenCount"))
            record_usage(
                u.get("promptTokenCount"),
                u.get("cachedContentTokenCount"),
                _n(u.get("candidatesTokenCount")) + thoughts,
                thoughts,
            )
        return data

    # ---------- 明示的なコンテキストキャッシュ ----------

    def _prefix(self, messages: Messages) -> tuple[str, Messages] | None:
        """本文 (最後の user) より前の部分と、そのキー。例がなければ None。"""
        prefix = messages[:-1]
        if not self.context_cache or not any(m["role"] != "system" for m in prefix):
            return None
        blob = json.dumps({"model": self.model, "prefix": prefix}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest(), prefix

    def _cache_name(self, key: str, prefix: Messages) -> str | None:
        """使えるキャッシュの名前。CONTEXT_CACHE_AFTER 回目の呼び出しで作る (作るのは1つのスレッドだけ)。"""
        with self._cc_lock:
            if key in self._cc_off:
                return None
            hit = self._cc_name.get(key)
            if hit and hit[1] > time.monotonic():
                return hit[0]
            n = self._cc_count[key] = self._cc_count.get(key, 0) + 1
            if hit:  # 期限切れ → 作り直す
                del self._cc_name[key]
            elif n < CONTEXT_CACHE_AFTER:
                return None
            self._cc_off.add(key)  # 作っている間、ほかのスレッドは全文を送る
        body = self.build_body(prefix + [{"role": "user", "content": "-"}], {})
        req = {
            "model": f"models/{self.model}",
            "contents": body["contents"][:-1],
            "ttl": f"{CONTEXT_CACHE_TTL}s",
        }
        if "systemInstruction" in body:
            req["systemInstruction"] = body["systemInstruction"]
        try:
            data = _http.post_json(f"{self.api_base}/cachedContents", req, {"x-goog-api-key": self.api_key},
                                   timeout=self.timeout, retries=0)
            name = data["name"]
        except (ProviderError, KeyError, TypeError):
            return None  # 作れなかった (前置きが短すぎる、モデルが対応していない など)。この前置きでは使わない
        with self._cc_lock:
            self._cc_name[key] = (name, time.monotonic() + CONTEXT_CACHE_TTL - 30)
            self._cc_off.discard(key)
        return name

    def _drop_cache(self, key: str) -> None:
        with self._cc_lock:
            self._cc_name.pop(key, None)
            self._cc_off.add(key)

    def complete(self, messages: Messages, schema: dict, *, schema_name: str = "result") -> dict:
        pk = self._prefix(messages)
        name = self._cache_name(*pk) if pk else None
        n_prefix = sum(1 for m in messages[:-1] if m["role"] != "system")

        def body_for(msgs: Messages, seed: bool) -> dict:
            body = self.build_body(msgs, schema, seed=seed)
            if name is None:
                return body
            return {"cachedContent": name, "contents": body["contents"][n_prefix:],
                    "generationConfig": body["generationConfig"]}

        def post(msgs: Messages, seed: bool) -> dict:
            nonlocal name
            try:
                return self._post(body_for(msgs, seed))
            except _http.HTTPError as e:
                if name is None or e.status not in (400, 403, 404):
                    raise
                self._drop_cache(pk[0])  # キャッシュを使えなかった → 全文で送り直し、以後この前置きでは使わない
                name = None
                return self._post(body_for(msgs, seed))

        def send(msgs: Messages) -> str:
            # 並列の呼び出しが先に _use_seed を変えても、この呼び出しが実際に送った設定で再試行を判断する
            with_seed = self._use_seed and not self.thinking_level
            try:
                data = post(msgs, with_seed)
            except _http.HTTPError as e:
                if e.status == 400 and with_seed and "seed" in e.body.lower():
                    self._use_seed = False
                    try:
                        data = post(msgs, False)
                    except _http.HTTPError as e2:
                        raise ProviderError(str(e2)) from e2
                else:
                    raise ProviderError(str(e)) from e
            try:
                cand = data["candidates"][0]
            except (KeyError, IndexError, TypeError) as e:
                raise ProviderError(f"{self.label}: 想定外の応答です: {str(data)[:300]}") from e
            parts = (cand.get("content") or {}).get("parts") if isinstance(cand, dict) else None
            text = "".join(p.get("text", "") for p in parts or [])
            if isinstance(cand, dict) and cand.get("finishReason") == "MAX_TOKENS":
                # 上限を送っていないので、モデルの最大の出力で切れている。上げて送り直す余地はない
                try:
                    _http.parse_json_lenient(text)
                except ValueError:
                    raise ProviderError(
                        f"{self.label}: 出力がモデルの上限で切れました (思考を含む)。--max-chars を小さくするか、思考レベルを下げてください"
                    ) from None
            if parts is None:
                raise ProviderError(f"{self.label}: 想定外の応答です: {str(data)[:300]}")
            return text

        return self._complete_text_with_retry(send, messages)
