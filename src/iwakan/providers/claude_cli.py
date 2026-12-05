"""Claude Code の claude コマンドを判定役として使うアダプター (--model claude-cli:<モデル>)。

API キーは使わず、手元で認証済みの claude コマンドを呼ぶ。
呼び出し方: claude -p --model <モデル> に、会話全体を1つのテキストにまとめたプロンプトを標準入力で渡す。
claude には構造化出力がないので、出力から JSON を読み取り、読めなければ1回だけ再試行する。

- claude は、実行したフォルダの CLAUDE.md やフックを読み込む。判定役が利用者の書き方の指示に引きずられないよう、
  中身が空の一時フォルダで実行する。
- フックから呼んだときに、呼ばれた claude がまたフックを動かして、呼び出しが止まらなくなるのを防ぐため、
  環境変数 IWAKAN_CHILD=1 を付けて実行する (iwakan のフックはこれを見て何もしない)。
- コマンドは環境変数 IWAKAN_CLAUDE_COMMAND で差し替えられる。
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile

from .agy import render_prompt
from .base import Messages, Provider, ProviderError

DEFAULT_CLAUDE_CLI_MODEL = "opus"


def claude_command() -> list[str]:
    return shlex.split(os.environ.get("IWAKAN_CLAUDE_COMMAND", "claude"))


class ClaudeCliProvider(Provider):
    name = "claude-cli"

    def __init__(self, model: str = DEFAULT_CLAUDE_CLI_MODEL, *, timeout: float = 900.0):
        self.model = model or DEFAULT_CLAUDE_CLI_MODEL
        self.command = claude_command()
        if not self.command or shutil.which(self.command[0]) is None:
            raise ProviderError(
                f"claude コマンドが見つかりません ({' '.join(self.command) or '空'})。"
                "Claude Code を入れるか、IWAKAN_CLAUDE_COMMAND で場所を指定してください。"
            )
        self.timeout = timeout

    @property
    def params(self) -> dict:
        return {"via": "claude-cli"}

    def _run(self, prompt: str) -> str:
        env = {**os.environ, "IWAKAN_CHILD": "1"}
        try:
            with tempfile.TemporaryDirectory(prefix="iwakan-") as d:
                r = subprocess.run([*self.command, "-p", "--model", self.model], input=prompt, capture_output=True,
                                   text=True, timeout=self.timeout, cwd=d, env=env)
        except subprocess.TimeoutExpired as e:
            raise ProviderError(f"{self.label}: {self.timeout:.0f}秒で応答がありませんでした") from e
        except (OSError, ValueError) as e:
            raise ProviderError(f"{self.label}: claude コマンドを実行できませんでした: {e}") from e
        if r.returncode != 0:
            raise ProviderError(f"{self.label}: 終了コード {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}")
        return r.stdout

    def complete(self, messages: Messages, schema: dict, *, schema_name: str = "result") -> dict:
        return self._complete_text_with_retry(lambda msgs: self._run(render_prompt(msgs, schema)), messages)
