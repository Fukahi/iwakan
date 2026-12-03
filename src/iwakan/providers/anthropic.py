"""Anthropic Messages API のアダプター。

構造化出力には、ツール1つを強制する tool_choice を使う (返り値はツールの input)。
system (指示と分類表) にはプロンプトキャッシュの印 (cache_control) を付け、同じ指示の2回目以降の入力費用を下げる。
"""
from __future__ import annotations

import os

from . import _http
from .base import Messages, Provider, ProviderError

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"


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

    def build_body(self, messages: Messages, schema: dict, schema_name: str) -> dict:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        conv = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        body = {
            "model": self.model,
            "max_tokens": self.max_tokens,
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
            body["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        return body

    def complete(self, messages: Messages, schema: dict, *, schema_name: str = "result") -> dict:
        body = self.build_body(messages, schema, schema_name)
        headers = {"x-api-key": self.api_key, "anthropic-version": API_VERSION}
        try:
            data = _http.post_json(self.api_url, body, headers, timeout=self.timeout)
        except _http.HTTPError as e:
            raise ProviderError(str(e)) from e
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
