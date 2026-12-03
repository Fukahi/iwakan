"""プロバイダの共通部分。アダプターは complete(messages, schema) -> dict の1メソッドだけを持つ。"""
from __future__ import annotations

import re
import threading
from typing import Any

from ._http import ProviderError, parse_json_lenient

Messages = list[dict[str, str]]  # {"role": "system" | "user" | "assistant", "content": str}

RETRY_JSON_MESSAGE = "直前の返答は JSON として読めませんでした。指定の形式の JSON だけを返してください。"


USAGE_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens", "thinking_tokens")

_usage = threading.local()


def start_usage() -> None:
    """このスレッドで、これから送るリクエストのトークン数を数え始める。"""
    _usage.acc = {"requests": 0, **{k: 0 for k in USAGE_KEYS}}


def take_usage() -> dict:
    """start_usage からあとに数えた分を返して、数えるのをやめる。"""
    acc = getattr(_usage, "acc", None)
    _usage.acc = None
    return acc or {"requests": 0, **{k: 0 for k in USAGE_KEYS}}


def record_usage(input_tokens=0, cached_input_tokens=0, output_tokens=0, thinking_tokens=0) -> None:
    """1回の応答のトークン数を足す。数え始めていなければ何もしない。

    input_tokens はキャッシュから読んだ分を含む入力全体、output_tokens は思考を含む課金対象の出力。
    """
    acc = getattr(_usage, "acc", None)
    if acc is None:
        return
    acc["requests"] += 1
    for k, v in zip(USAGE_KEYS, (input_tokens, cached_input_tokens, output_tokens, thinking_tokens)):
        acc[k] += _count(v)


def _count(v: Any) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


class Provider:
    name: str = "base"
    model: str = ""
    # 同時に呼べる数の上限 (None なら制限なし)。呼ぶ順に結果が決まるアダプターは 1 にする
    max_concurrency: int | None = None

    def complete(self, messages: Messages, schema: dict, *, schema_name: str = "result") -> dict:
        raise NotImplementedError

    @property
    def params(self) -> dict:
        """キャッシュのキーと meta に記録する生成パラメータ。"""
        return {"temperature": 0}

    @property
    def effective_params(self) -> dict:
        """実際に送った生成パラメータ (meta に記録する)。送れなかった seed などを除く。"""
        return self.params

    @property
    def label(self) -> str:
        return f"{self.name}:{self.model}"

    @property
    def family(self) -> str:
        return family_of(self.model)

    # 構造化出力がない場合の共通処理: JSON として読めなければ1回だけ再試行する
    def _complete_text_with_retry(self, send, messages: Messages) -> dict:
        """JSON オブジェクトとして読めなければ (配列や文だけなど) 1回だけ再試行する。"""
        text = send(messages)
        out = _parse_object(text)
        if out is None:
            retry = list(messages) + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": RETRY_JSON_MESSAGE},
            ]
            text = send(retry)
            out = _parse_object(text)
            if out is None:
                raise ProviderError(f"{self.label}: 再試行後も JSON オブジェクトとして読めませんでした: {text[:200]!r}")
        return out


def _parse_object(text: str) -> dict | None:
    try:
        out = parse_json_lenient(text)
    except ValueError:
        return None
    return out if isinstance(out, dict) else None


_FAMILIES: list[tuple[str, str]] = [
    (r"(^|/)(gpt|o\d|chatgpt|text-davinci|openai)", "openai"),
    (r"(^|/)claude", "anthropic"),
    (r"(^|/)(gemini|gemma|palm)", "google"),
    (r"(^|/)(meta-)?llama", "meta"),
    (r"(^|/)qwen", "qwen"),
    (r"(^|/)(mistral|mixtral|codestral|ministral)", "mistral"),
    (r"(^|/)deepseek", "deepseek"),
    (r"(^|/)(phi)", "microsoft"),
    (r"(^|/)(command|aya)", "cohere"),
    (r"(^|/)grok", "xai"),
    (r"(^|/)(llm-jp)", "llm-jp"),
    (r"(^|/)(sarashina)", "sbintuitions"),
    (r"(^|/)(mock)", "mock"),
]


def family_of(model: str | None) -> str:
    """モデル名から系列を推定する。分からなければ "unknown"。"""
    if not model:
        return "unknown"
    m = model.lower().split(":")[-1]
    for pat, fam in _FAMILIES:
        if re.search(pat, m):
            return fam
    return "unknown"


def strip_unsupported_for_gemini(schema: Any) -> Any:
    """Gemini の responseSchema が受け付けないキーワードを除く。"""
    if isinstance(schema, dict):
        out = {}
        for k, v in schema.items():
            if k in ("additionalProperties", "$schema"):
                continue
            out[k] = strip_unsupported_for_gemini(v)
        if out.get("type") in ("integer", "number") and "enum" in out:
            vals = out.pop("enum")
            out["minimum"], out["maximum"] = min(vals), max(vals)
        return out
    if isinstance(schema, list):
        return [strip_unsupported_for_gemini(x) for x in schema]
    return schema
