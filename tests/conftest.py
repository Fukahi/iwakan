import pytest

from iwakan.cache import NullCache
from iwakan.judge import Judge
from iwakan.providers import MockProvider


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch, tmp_path):
    """テストでは実際のキーとキャッシュを使わない。"""
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_BASE_URL",
              "IWAKAN_PRICE_IN", "IWAKAN_PRICE_OUT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("IWAKAN_CACHE_DIR", str(tmp_path / "cache"))
    # 手元に agy があっても使わない (使うテストは偽の agy を用意する)
    monkeypatch.setenv("IWAKAN_AGY_COMMAND", "iwakan-test-no-such-agy")
    # 429 の待ちはホストごとにプロセス全体で共有するので、テストの間で持ち越さない
    from iwakan.providers import _http

    _http._host_wait.clear()


def fixed_judge(responses, **kw):
    """決まった返り値を返すジャッジ。"""
    prov = MockProvider("fixed", responses=responses)
    return Judge(provider=prov, cache=kw.pop("cache", NullCache()), **kw), prov
