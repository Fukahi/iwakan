import json

import iwakan.hook as hook
from iwakan.providers import MockProvider

REPLY = "結果が出ました。" + "補う箇所は 3 件でした。" * 30


def _transcript(tmp_path):
    p = tmp_path / "t.jsonl"
    rows = [
        {"type": "user", "message": {"content": "どう？"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": REPLY}]}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {}}]}},
    ]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return p


def _provider():
    return MockProvider(responses=[{"text": "x"}, {"map": [{"n": 2, "part": "読む人が自分で補う箇所は、全部で 3 件ありました。"}]}])


def test_stop_finds_and_blocks(tmp_path, monkeypatch):
    monkeypatch.delenv("IWAKAN_CHILD", raising=False)
    monkeypatch.setattr(hook, "make_provider", lambda spec: _provider())
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("IWAKAN_HOOK_LOG", str(log))
    out = hook.stop(json.dumps({"transcript_path": str(_transcript(tmp_path))}))
    assert out["decision"] == "block"
    assert "補う箇所は 3 件でした。" in out["reason"]
    assert log.read_text(encoding="utf-8").strip()


def test_stop_skips(tmp_path, monkeypatch):
    monkeypatch.setattr(hook, "make_provider", lambda spec: _provider())
    monkeypatch.delenv("IWAKAN_CHILD", raising=False)
    t = str(_transcript(tmp_path))
    assert hook.stop(json.dumps({"transcript_path": t, "stop_hook_active": True})) is None
    assert hook.stop(json.dumps({"last_assistant_message": "短い返事です。"})) is None
    monkeypatch.setenv("IWAKAN_CHILD", "1")
    assert hook.stop(json.dumps({"transcript_path": t})) is None


def test_english_reply_is_skipped(monkeypatch):
    monkeypatch.delenv("IWAKAN_CHILD", raising=False)
    monkeypatch.setattr(hook, "make_provider", lambda spec: _provider())
    en = "I've set it up so that iwakan checks each reply. " * 10 + "> 元の文: 使ってもらうのが一番です。"
    assert hook.japanese_ratio(en) < 0.5
    assert hook.stop(json.dumps({"last_assistant_message": en})) is None
    assert hook.japanese_ratio("`iwakan unfold` を使うと、詰め込みすぎた文が分かります。") > 0.9


def test_require_japanese(monkeypatch):
    monkeypatch.delenv("IWAKAN_CHILD", raising=False)
    monkeypatch.setattr(hook, "make_provider", lambda spec: _provider())
    en = "I've set it up so that iwakan checks each reply. " * 3
    monkeypatch.setenv("IWAKAN_HOOK_REQUIRE_JAPANESE", "1")
    out = hook.stop(json.dumps({"last_assistant_message": en}))
    assert out["decision"] == "block" and "日本語" in out["reason"]
    assert hook.stop(json.dumps({"last_assistant_message": en, "stop_hook_active": True})) is None
    monkeypatch.delenv("IWAKAN_HOOK_REQUIRE_JAPANESE")
    assert hook.stop(json.dumps({"last_assistant_message": en})) is None


def test_log_has_metadata_and_commits(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.delenv("IWAKAN_CHILD", raising=False)
    monkeypatch.setattr(hook, "make_provider", lambda spec: _provider())
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q", "--allow-empty", "-m", "init"],
                   cwd=repo, check=True)
    (repo / "other.txt").write_text("巻き込まない")
    subprocess.run(["git", "add", "other.txt"], cwd=repo, check=True)
    monkeypatch.setenv("GIT_AUTHOR_NAME", "a")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "a@b")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "a")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "a@b")
    log = repo / "data" / "log.jsonl"
    monkeypatch.setenv("IWAKAN_HOOK_LOG", str(log))
    monkeypatch.setenv("IWAKAN_HOOK_LOG_COMMIT", "1")
    hook.stop(json.dumps({"transcript_path": str(_transcript(tmp_path))}))
    rec = json.loads(log.read_text(encoding="utf-8"))
    assert rec["time"] and rec["model"] and "悪いと思う文体" in rec["prompt_rewrite"] and rec["pairs"]
    files = subprocess.run(["git", "show", "--name-only", "--format=", "HEAD"], cwd=repo, capture_output=True,
                           text=True).stdout.split()
    assert files == ["data/log.jsonl"]  # 記録のファイルだけを保存し、ほかの変更は巻き込まない
