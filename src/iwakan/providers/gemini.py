"""Gemini API (generateContent) のアダプター。

構造化出力には responseMimeType と responseSchema を使う。
seed を受け付けないときは外して送り直す。

思考レベルはモデル名の末尾で指定する (例: gemini-4-neon-medium → モデル gemini-4-neon、thinkingLevel "medium")。
思考レベルを指定したときは temperature と seed を送らない (Gemini 4 系は思考レベルで制御するため)。
"""
from __future__ import annotations

import os
import re

from . import _http
from .base import Messages, Provider, ProviderError, record_usage, strip_unsupported_for_gemini
from .base import _count as _n

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")
DEFAULT_TIMEOUT = 120.0
THINKING_TIMEOUT = 300.0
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

    def complete(self, messages: Messages, schema: dict, *, schema_name: str = "result") -> dict:
        def send(msgs: Messages) -> str:
            # 並列の呼び出しが先に _use_seed を変えても、この呼び出しが実際に送った設定で再試行を判断する
            with_seed = self._use_seed and not self.thinking_level
            try:
                data = self._post(self.build_body(msgs, schema, seed=with_seed))
            except _http.HTTPError as e:
                if e.status == 400 and with_seed and "seed" in e.body.lower():
                    self._use_seed = False
                    data = self._post(self.build_body(msgs, schema, seed=False))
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
