"""Anthropic Messages API のアダプター。

構造化出力には、ツール1つを強制する tool_choice を使う (返り値はツールの input)。
system (指示と分類表) と最後の例にプロンプトキャッシュの印 (cache_control) を付け、
毎回同じ固定部分 (指示・分類表・例) の2回目以降の入力費用を下げる。
出力の上限 (max_tokens) で切れたときは、上限を4倍にして送り直す (MAX_TOKENS_CAP まで)。上げた上限は次の呼び出しでも使う。
"""
from __future__ import annotations

import os
import threading

from . import _http
from .base import Messages, Provider, ProviderError, record_usage
from .base import _count as _n

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
MAX_TOKENS_CAP = 32768
_CACHE = {"type": "ephemeral"}


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, model: str, *, api_key: str | None = None, timeout: float = 120.0, max_tokens: int = 4096,
                 api_url: str | None = None):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ProviderError("ANTHROPIC_API_KEY が設定されていません")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.api_url = api_url or API_URL
        self._lock = threading.Lock()

    def build_body(self, messages: Messages, schema: dict, schema_name: str, max_tokens: int | None = None) -> dict:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        conv: list[dict] = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        # 最後の入力の直前 (例の最後) までを固定部分としてキャッシュする
        if len(conv) >= 2:
            fixed = conv[-2]
            fixed["content"] = [{"type": "text", "text": fixed["content"], "cache_control": _CACHE}]
        body = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": 0,
            "messages": conv,
            "tools": [
                {
                    "name": schema_name,
                    "description": "診断結果を返す。必ずこのツールで返す。",
                    "input_schema": schema,
                }
            ],
            "tool_choice": {"type": "tool", "name": schema_name},
        }
        if system:
            body["system"] = [{"type": "text", "text": system, "cache_control": _CACHE}]
        return body

    def _post(self, body: dict) -> dict:
        headers = {"x-api-key": self.api_key, "anthropic-version": API_VERSION}
        try:
            data = _http.post_json(self.api_url, body, headers, timeout=self.timeout)
        except _http.HTTPError as e:
            raise ProviderError(str(e)) from e
        u = data.get("usage") if isinstance(data, dict) else None
        if isinstance(u, dict):
            read = _n(u.get("cache_read_input_tokens"))
            record_usage(_n(u.get("input_tokens")) + read + _n(u.get("cache_creation_input_tokens")), read, u.get("output_tokens"), 0)
        return data

    def complete(self, messages: Messages, schema: dict, *, schema_name: str = "result") -> dict:
        tokens = self.max_tokens
        data = self._post(self.build_body(messages, schema, schema_name, tokens))
        # 出力の上限で切れたら (ツールの入力が途中で切れる)、上限を上げて送り直す
        while data.get("stop_reason") == "max_tokens" and tokens < MAX_TOKENS_CAP:
            tokens = min(MAX_TOKENS_CAP, tokens * 4)
            data = self._post(self.build_body(messages, schema, schema_name, tokens))
            with self._lock:
                self.max_tokens = max(self.max_tokens, tokens)
        if data.get("stop_reason") == "max_tokens":
            raise ProviderError(f"{self.label}: 出力が上限 ({tokens} トークン) で切れました")
        for block in data.get("content", []):
            if block.get("type") == "tool_use":
                out = block.get("input")
                if isinstance(out, dict):
                    return out
        # ツールを使わずに文で返した場合は、JSON として読んでみる
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        try:
            out = _http.parse_json_lenient(text)
        except ValueError as e:
            raise ProviderError(f"{self.label}: 構造化出力がありませんでした: {str(data)[:300]}") from e
        if not isinstance(out, dict):
            raise ProviderError(f"{self.label}: JSON オブジェクトではありません")
        return out
