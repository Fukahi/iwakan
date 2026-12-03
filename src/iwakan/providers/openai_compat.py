"""OpenAI 互換 API のアダプター (OpenAI、OpenRouter、vLLM、Ollama など)。

構造化出力 (json_schema) を使う。サーバーが受け付けなければ、
seed → json_schema → 温度 の順に外して試し、通った組み合わせを覚えておく。
構造化出力がないときは、JSON として読めなければ1回だけ再試行する。

出力の上限 (max_tokens) に達して応答が空や途中で切れたとき (思考モデルが思考で上限を使い切ったときなど) は、
上限を4倍にして送り直す (MAX_TOKENS_CAP まで)。上げた上限は次の呼び出しでも使う。
"""
from __future__ import annotations

import json
import os
import threading

from . import _http
from .base import Messages, Provider, ProviderError

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MAX_TOKENS = 4096
MAX_TOKENS_CAP = 32768

# 送信内容の段階 (上から順に試す)
_VARIANTS = [
    {"seed": True, "format": "json_schema", "temperature": True},
    {"seed": False, "format": "json_schema", "temperature": True},
    {"seed": False, "format": "json_object", "temperature": True},
    {"seed": False, "format": None, "temperature": True},
    {"seed": False, "format": None, "temperature": False},
]


# --base-url で指定した接続先に送るキーの環境変数。OPENAI_API_KEY は送らない
COMPAT_KEY_ENV = "IWAKAN_API_KEY"


def _key_from_env(explicit_base_url: str | None, base_url: str, api_key_env: str | None) -> str | None:
    """環境変数からキーを選ぶ。

    OPENAI_API_KEY は OpenAI 本体か、OPENAI_BASE_URL で指定した接続先 (OpenAI SDK と同じ組み合わせ) にだけ送る。
    --base-url で別の接続先を指定したときは、IWAKAN_API_KEY (api_key_env で変更可) だけを使う。
    api_key_env は base_url と一緒のときだけ受け付ける。
    ローカルモデルや別のサービスに切り替えたとき、OpenAI のキーが送られないようにするため。
    """
    if explicit_base_url and base_url != DEFAULT_BASE_URL:
        return os.environ.get(api_key_env or COMPAT_KEY_ENV)
    if api_key_env:  # 互換サーバー用のキーを OpenAI 本体に送らない
        raise ProviderError("api_key_env は base_url と一緒に指定してください")
    return os.environ.get("OPENAI_API_KEY")


class OpenAICompatProvider(Provider):
    name = "openai"

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        seed: int = 0,
        timeout: float = 120.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else _key_from_env(base_url, self.base_url, api_key_env)
        if self.base_url == DEFAULT_BASE_URL and not self.api_key:
            raise ProviderError("OPENAI_API_KEY が設定されていません")
        self.seed = seed
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._variant = 0
        # 推論モデル (o 系など) は max_tokens を受け付けず max_completion_tokens を求める
        self._token_param = "max_tokens"
        self._lock = threading.Lock()
        self._can_raise_tokens = True  # 大きな上限を受け付けないサーバーでは上げるのをやめる
        if base_url:
            self.name = "openai-compat"

    @property
    def params(self) -> dict:
        return {"temperature": 0, "seed": self.seed, "base_url": self.base_url}

    @property
    def effective_params(self) -> dict:
        v = _VARIANTS[self._variant]
        p: dict = {"base_url": self.base_url}
        if v["temperature"]:
            p["temperature"] = 0
        if v["seed"]:
            p["seed"] = self.seed
        return p

    def _body(self, messages: Messages, schema: dict, schema_name: str, v: dict, max_tokens: int | None = None) -> dict:
        if v["format"] != "json_schema":
            messages = _with_schema_hint(messages, schema)
        body: dict = {"model": self.model, "messages": messages, self._token_param: max_tokens or self.max_tokens}
        if v["temperature"]:
            body["temperature"] = 0
        if v["seed"]:
            body["seed"] = self.seed
        if v["format"] == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            }
        elif v["format"] == "json_object":
            body["response_format"] = {"type": "json_object"}
        return body

    def _post(self, body: dict) -> dict:
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return _http.post_json(f"{self.base_url}/chat/completions", body, headers, timeout=self.timeout)

    def complete(self, messages: Messages, schema: dict, *, schema_name: str = "result") -> dict:
        last_err: Exception | None = None
        for i in range(self._variant, len(_VARIANTS)):
            v = _VARIANTS[i]
            try:
                data = self._post_with_token_fallback(messages, schema, schema_name, v)
            except _http.HTTPError as e:
                if e.status in (400, 422):  # パラメータを受け付けない → 次の段階へ
                    last_err = e
                    continue
                raise ProviderError(str(e)) from e
            with self._lock:  # 並列の呼び出しが段階を戻さないように
                self._variant = max(self._variant, i)
            text = _content(data)
            if v["format"] == "json_schema":
                try:
                    out = _http.parse_json_lenient(text)
                except ValueError:
                    out = None  # 構造化出力でも壊れることがある → 下の再試行へ
                if isinstance(out, dict):
                    return out

            def send(msgs: Messages) -> str:
                return _content(self._post_with_token_fallback(msgs, schema, schema_name, v))

            # 1回目の返答を使い回すため、最初の send だけ差し替える
            first = {"used": False}

            def send_once(msgs: Messages) -> str:
                if not first["used"]:
                    first["used"] = True
                    return text
                return send(msgs)

            return self._complete_text_with_retry(send_once, messages)
        raise ProviderError(f"{self.label}: どの送信形式も受け付けられませんでした: {last_err}")


    def _post_with_token_fallback(self, messages: Messages, schema: dict, schema_name: str, v: dict) -> dict:
        tokens = self.max_tokens
        data = self._post_tokens(messages, schema, schema_name, v, tokens)
        # 出力の上限で切れて JSON が読めないときは、上限を上げて送り直す
        while _cut_by_limit(data) and self._can_raise_tokens and tokens < MAX_TOKENS_CAP:
            tokens = min(MAX_TOKENS_CAP, tokens * 4)
            try:
                data = self._post_tokens(messages, schema, schema_name, v, tokens)
            except _http.HTTPError as e:
                if e.status in (400, 422):  # 大きな上限を受け付けない → 切れた応答のまま返す
                    self._can_raise_tokens = False
                    break
                raise
            with self._lock:
                self.max_tokens = max(self.max_tokens, tokens)
        return data

    def _post_tokens(self, messages: Messages, schema: dict, schema_name: str, v: dict, tokens: int) -> dict:
        try:
            return self._post(self._body(messages, schema, schema_name, v, tokens))
        except _http.HTTPError as e:
            if e.status == 400 and self._token_param == "max_tokens" and "max_completion_tokens" in e.body:
                self._token_param = "max_completion_tokens"
                return self._post(self._body(messages, schema, schema_name, v, tokens))
            raise


def _with_schema_hint(messages: Messages, schema: dict) -> Messages:
    """構造化出力を使えないときは、スキーマを system の末尾に足す (すでに載っていれば足さない)。"""
    blob = json.dumps(schema, ensure_ascii=False)
    hint = "出力は次の JSON スキーマに合う JSON 1つだけにしてください。\n" + blob
    out = [dict(m) for m in messages]
    for m in out:
        if m["role"] == "system":
            if blob not in m["content"]:
                m["content"] += "\n\n" + hint
            return out
    return [{"role": "system", "content": hint}] + out


def _cut_by_limit(data: dict) -> bool:
    """出力の上限で切れて、使える JSON が返っていないか。

    finish_reason が "length" か、本文が空のときに、本文が JSON オブジェクトとして読めなければ切れたとみなす。
    """
    try:
        choice = data["choices"][0]
        msg = choice["message"]
    except (KeyError, IndexError, TypeError):
        return False
    if msg.get("refusal"):
        return False
    text = msg.get("content") or ""
    if choice.get("finish_reason") != "length" and text.strip():
        return False
    try:
        return not isinstance(_http.parse_json_lenient(text), dict)
    except ValueError:
        return True


def _content(data: dict) -> str:
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise ProviderError(f"想定外の応答です: {str(data)[:300]}") from e
    if msg.get("refusal"):
        raise ProviderError(f"モデルが応答を拒否しました: {msg['refusal']}")
    return msg.get("content") or ""
