"""Claude Code のフックから iwakan を動かす (iwakan hook stop)。

Stop フック (Claude が返事を書き終えたときに動くフック) として登録すると、返事を iwakan unfold にかけ、
詰め込みすぎた文が見つかったら、指摘をユーザーに見せるよう Claude に頼む。

設定の例 (.claude/settings.json または ~/.claude/settings.json):
  {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "iwakan hook stop", "timeout": 900}]}]}}

環境変数
- IWAKAN_HOOK_MODEL     判定役 (既定: claude-cli:opus。手元の claude コマンドを使う)
- IWAKAN_HOOK_MIN_CHARS これより短い返事は調べない (既定: 300字)
  文字のうち日本語の字 (ひらがな、カタカナ、漢字) が半分に満たない返事も、日本語の返事ではないとみなして調べない
- IWAKAN_HOOK_TOP       見せる指摘の数 (既定: 5)
- IWAKAN_HOOK_REQUIRE_JAPANESE  1 にすると、日本語でない返事 (50字以上) を、日本語で書き直してもらう
- IWAKAN_HOOK_MODE      show (既定: 指摘をそのまま見せてもらう) / fix (指摘をもとに返事を書き直してもらう)
- IWAKAN_HOOK_LOG       結果を書き足していく .jsonl のパス (省略時は書かない)。1行に、日時、判定役、頼み方の言葉、
                        元の返事、書き直し、全部の文の組 (pairs)、指摘 (findings) が入る
- IWAKAN_HOOK_LOG_COMMIT 1 にすると、書き足すたびに記録のファイルだけを git に保存して push する
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .providers import ProviderError, make_provider
from . import __version__
from .unfold import PROMPT_MAP, PROMPT_REWRITE, render_unfold, unfold

COMMIT_TRAILER = "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"


def save_log(log: str, record: dict, *, commit: bool = False) -> None:
    """記録を .jsonl に1行書き足す。commit=True なら、そのファイルだけを git に保存して、裏で push する。

    git に保存するのは記録のファイルだけ (ほかの変更は巻き込まない)。push に失敗しても返事は止めない。
    """
    path = Path(os.path.expanduser(log))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if not commit:
        return
    try:
        cwd = str(path.parent.resolve())
        subprocess.run(["git", "add", "--", path.name], cwd=cwd, capture_output=True, timeout=30)
        r = subprocess.run(["git", "commit", "-q", "-m", "unfold の記録を追加" + COMMIT_TRAILER, "--", path.name],
                           cwd=cwd, capture_output=True, timeout=30)
        if r.returncode == 0:
            subprocess.Popen(["git", "push", "-q", "origin", "HEAD"], cwd=cwd, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"iwakan hook: 記録を git に保存できませんでした: {e}", file=sys.stderr)


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text")


def last_reply(transcript: Path) -> str:
    """記録の最後にある、Claude の文章の返事。"""
    last = ""
    for line in transcript.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") == "assistant":
            t = _text_of(d.get("message", {}).get("content")).strip()
            if t:
                last = t
    return last


_JA = re.compile(r"[ぁ-んァ-ヶー一-龯々]")
_LATIN = re.compile(r"[A-Za-z]")


def japanese_ratio(text: str) -> float:
    """文字 (日本語の字と英字) のうち、日本語の字 (ひらがな、カタカナ、漢字) の割合。コードの部分は数えない。"""
    t = re.sub(r"```.*?```", "", text, flags=re.S)
    t = re.sub(r"`[^`\n]*`", "", t)
    ja = len(_JA.findall(t))
    total = ja + len(_LATIN.findall(t))
    return ja / total if total else 0.0


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def stop(stdin: str) -> dict | None:
    """Stop フックの本体。Claude Code に返す JSON (なければ None) を返す。"""
    if os.environ.get("IWAKAN_CHILD"):
        return None  # iwakan が判定役として呼んだ claude の中では動かない
    try:
        ev = json.loads(stdin or "{}")
    except json.JSONDecodeError:
        return None
    if ev.get("stop_hook_active"):
        return None  # このフックで続けてもらった返事は、もう調べない
    text = str(ev.get("last_assistant_message") or "").strip()
    if not text and ev.get("transcript_path"):
        p = Path(ev["transcript_path"]).expanduser()
        if p.is_file():
            text = last_reply(p)
    if japanese_ratio(text) < 0.5:
        # 日本語の返事ではない (英語の返事に日本語の引用が少し入っているだけ、など)。調べずに、
        # IWAKAN_HOOK_REQUIRE_JAPANESE=1 なら日本語で書き直してもらう
        if os.environ.get("IWAKAN_HOOK_REQUIRE_JAPANESE") == "1" and len(text) >= 50:
            return {"decision": "block", "reason": (
                "今の返事は日本語で書かれていません。ユーザーへの返事は必ず日本語で書く決まりです。"
                "同じ内容を、日本語で書き直して、もう一度返事をしてください。英語で書いたことには一言だけ触れてください。")}
        return None
    if len(text) < _env_int("IWAKAN_HOOK_MIN_CHARS", 300):
        return None
    spec = os.environ.get("IWAKAN_HOOK_MODEL") or "claude-cli:opus"
    provider = make_provider(spec)
    res = unfold(provider, text)
    log = os.environ.get("IWAKAN_HOOK_LOG")
    if log:
        record = {
            "time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "session_id": ev.get("session_id"),
            "model": spec,
            "iwakan_version": __version__,
            "prompt_rewrite": PROMPT_REWRITE,
            "prompt_map": PROMPT_MAP,
            **res.to_dict(),
        }
        save_log(log, record, commit=os.environ.get("IWAKAN_HOOK_LOG_COMMIT") == "1")
    if not res.findings:
        return None
    body = render_unfold(res, top=_env_int("IWAKAN_HOOK_TOP", 5))
    if os.environ.get("IWAKAN_HOOK_MODE") == "fix":
        head = ("iwakan unfold が、今の返事の中で説明を削って詰め込みすぎた文を見つけました。"
                "下の書き直しを参考に、説明を足して、返事全体をもう一度書いてください。")
    else:
        head = ("iwakan unfold が、今の返事の中で説明を削って詰め込みすぎた文を見つけました。"
                "返事は書き直さずに、次の指摘を、手を加えずにそのままユーザーに見せてください。")
    return {"decision": "block", "reason": head + "\n\n" + body}


def main(argv: list[str]) -> int:
    if argv[:1] != ["stop"]:
        print("使い方: iwakan hook stop  (Claude Code の Stop フックとして登録する)", file=sys.stderr)
        return 2
    try:
        out = stop(sys.stdin.read())
    except (ProviderError, ValueError, OSError) as e:
        print(f"iwakan hook: {e}", file=sys.stderr)  # 失敗しても返事は止めない
        return 0
    if out:
        print(json.dumps(out, ensure_ascii=False))
    return 0
