"""Antigravity CLI (agy) を判定役として使うアダプター (--model agy:<モデル>)。

API キーは使わず、手元で認証済みの agy コマンドを呼ぶ。
呼び出し方: agy --model <モデル> -p "<プロンプト>"。プロンプトは会話全体を1つのテキストにまとめたもの。
agy には構造化出力がないので、出力から JSON を読み取り、読めなければ1回だけ再試行する。
コマンドは環境変数 IWAKAN_AGY_COMMAND で差し替えられる (例: "agy" 以外の場所にあるとき)。
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess

from .base import Messages, Provider, ProviderError

DEFAULT_AGY_MODEL = "gemini-4-neon-medium"
_LABEL = {"system": "指示", "user": "入力", "assistant": "回答例"}


def agy_command() -> list[str]:
    return shlex.split(os.environ.get("IWAKAN_AGY_COMMAND", "agy"))


def agy_available() -> bool:
    cmd = agy_command()
    return bool(cmd) and shutil.which(cmd[0]) is not None


def render_prompt(messages: Messages, schema: dict) -> str:
    """会話 (指示・回答例・入力) を1つのテキストにまとめ、JSON だけを返すよう指示を添える。"""
    parts = [f"### {_LABEL.get(m['role'], m['role'])}\n{m['content']}" for m in messages]
    blob = json.dumps(schema, ensure_ascii=False)
    tail = "### 出力のしかた\n最後の入力に対する回答だけを、JSON 1つで出力してください。前後に説明やコードブロックを付けないこと。"
    if not any(blob in m["content"] for m in messages):  # 指示にスキーマがすでにあれば重ねない
        tail = tail.replace("JSON 1つ", "次の JSON スキーマに合う JSON 1つ") + "\n" + blob
    parts.append(tail)
    return "\n\n".join(parts)


class AgyProvider(Provider):
    name = "agy"

    def __init__(self, model: str = DEFAULT_AGY_MODEL, *, timeout: float = 900.0):
        self.model = model or DEFAULT_AGY_MODEL
        self.command = agy_command()
        if not agy_available():
            raise ProviderError(
                f"agy コマンドが見つかりません ({' '.join(self.command) or '空'})。"
                "Antigravity CLI を入れて認証するか、IWAKAN_AGY_COMMAND で場所を指定してください。"
            )
        self.timeout = timeout

    @property
    def params(self) -> dict:
        # 温度は agy から指定できない。キャッシュのキーには経路とモデルだけを入れる
        return {"via": "agy-cli"}

    def _run(self, prompt: str) -> str:
        try:
            r = subprocess.run(
                [*self.command, "--model", self.model, "-p", prompt],
                capture_output=True, text=True, timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as e:
            raise ProviderError(f"{self.label}: {self.timeout:.0f}秒で応答がありませんでした") from e
        except (OSError, ValueError) as e:  # 実行できない、引数が長すぎる、など
            raise ProviderError(f"{self.label}: Antigravity CLI (agy) を実行できませんでした: {e}") from e
        if r.returncode != 0:
            raise ProviderError(f"{self.label}: 終了コード {r.returncode}: {r.stderr.strip()[-300:]}")
        return r.stdout

    def complete(self, messages: Messages, schema: dict, *, schema_name: str = "result") -> dict:
        return self._complete_text_with_retry(lambda msgs: self._run(render_prompt(msgs, schema)), messages)
