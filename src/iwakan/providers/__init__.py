"""ジャッジの接続先。make_provider でモデル指定からアダプターを作る。

指定の書き方:
  "agy:<モデル名>" / "claude-cli:<モデル名>" (Claude Code の claude コマンド) / "gemini:<モデル名>" / "openai:<モデル名>" / "anthropic:<モデル名>" / "mock" / "replay:<フォルダ>"
  プレフィックスなしのモデル名は、名前から接続先を推定する (claude → Anthropic、gemini → Gemini、それ以外は OpenAI 互換)。
  base_url を渡すと、OpenAI 互換として扱う (ローカルモデルなど)。ただし agy: / gemini: / anthropic: / mock /
  replay: のように接続先を明示した指定には base_url を使わない (--judges で混在させられる)。
  base_url の接続先には OPENAI_API_KEY を送らない。キーは IWAKAN_API_KEY か、api_key_env で指定した環境変数から読む。
モデルを省くと、標準の判定役 Gemini (gemini-4-neon、思考レベル medium) を使う。
経路は Antigravity CLI (agy コマンド) があればそれ、なければ GEMINI_API_KEY (GOOGLE_API_KEY) の API。
どちらもなければ ANTHROPIC → OPENAI のキーの順で、それぞれの既定モデルを使う。
"""
from __future__ import annotations

import os

from .agy import DEFAULT_AGY_MODEL, AgyProvider, agy_available
from .anthropic import AnthropicProvider
from .base import Provider, ProviderError, family_of
from .claude_cli import DEFAULT_CLAUDE_CLI_MODEL, ClaudeCliProvider
from .gemini import GeminiProvider
from .mock import MockProvider
from .openai_compat import OpenAICompatProvider
from .replay import PendingResponses, ReplayProvider

# 標準の判定役
DEFAULT_JUDGE = "gemini-4-neon-medium"
DEFAULT_MODELS = {
    "agy": DEFAULT_AGY_MODEL,
    "gemini": DEFAULT_JUDGE,
    "anthropic": "claude-sonnet-5-5",  # 標準以外。比較用
    "openai": "gpt-4.1-mini",  # 標準以外。比較用
}

_PREFIXES = {
    "openai": "openai",
    "openai-compat": "openai",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "gemini": "gemini",
    "google": "gemini",
    "mock": "mock",
    "agy": "agy",
    "claude-cli": "claude-cli",
}


def _detect_from_env() -> str | None:
    if agy_available():
        return "agy"
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return None


def parse_spec(spec: str | None) -> tuple[str | None, str | None]:
    """"anthropic:claude-x" → ("anthropic", "claude-x")。"""
    if not spec:
        return None, None
    if spec.startswith("replay:"):
        return "replay", spec.split(":", 1)[1]
    if spec == "mock" or spec.startswith("mock:"):
        return "mock", spec.split(":", 1)[1] if ":" in spec else "mock-0"
    if ":" in spec:
        head, rest = spec.split(":", 1)
        if head.lower() in _PREFIXES:
            return _PREFIXES[head.lower()], rest
    fam = family_of(spec)
    if fam == "anthropic":
        return "anthropic", spec
    if fam == "google" and spec.lower().startswith("gemini"):
        return "gemini", spec
    return "openai", spec


def _explicit_non_openai(spec: str | None) -> bool:
    if not spec:
        return False
    if spec == "mock" or spec.startswith(("mock:", "replay:")):
        return True
    head = spec.split(":", 1)[0].lower() if ":" in spec else ""
    return _PREFIXES.get(head) in ("anthropic", "gemini", "agy", "claude-cli")


def make_provider(
    model: str | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
) -> Provider:
    if base_url and not _explicit_non_openai(model):
        if not model:
            raise ProviderError("--base-url を使うときは --model も指定してください")
        kind, name = parse_spec(model)
        # "openai:x" は x、それ以外 (例: anthropic/claude-x を OpenRouter で) は指定のまま
        name = name if model.lower().startswith(("openai:", "openai-compat:")) else model
        return OpenAICompatProvider(name, base_url=base_url, api_key=api_key, api_key_env=api_key_env)
    kind, name = parse_spec(model)
    if kind is None:
        kind = _detect_from_env()
        if kind is None:
            raise ProviderError(
                "判定役が見つかりません (APIキーが見つかりません)。標準の判定役 Gemini を使うには、"
                "GEMINI_API_KEY を設定するか、Antigravity CLI (agy) を入れて認証してください。"
                "ほかに ANTHROPIC_API_KEY、OPENAI_API_KEY、--base-url (ローカルの OpenAI 互換サーバー) も使えます。"
            )
        name = DEFAULT_MODELS[kind]
    if kind == "mock":
        return MockProvider(name or "mock-0")
    if kind == "replay":
        return ReplayProvider(name)
    if kind == "agy":
        return AgyProvider(name or DEFAULT_AGY_MODEL)
    if kind == "claude-cli":
        return ClaudeCliProvider(name or DEFAULT_CLAUDE_CLI_MODEL)
    if kind == "anthropic":
        return AnthropicProvider(name, api_key=api_key)
    if kind == "gemini":
        return GeminiProvider(name, api_key=api_key)
    return OpenAICompatProvider(name, api_key=api_key, api_key_env=api_key_env)


__all__ = [
    "Provider",
    "ProviderError",
    "MockProvider",
    "ReplayProvider",
    "PendingResponses",
    "OpenAICompatProvider",
    "AnthropicProvider",
    "GeminiProvider",
    "AgyProvider",
    "ClaudeCliProvider",
    "DEFAULT_JUDGE",
    "DEFAULT_MODELS",
    "make_provider",
    "parse_spec",
    "family_of",
]
