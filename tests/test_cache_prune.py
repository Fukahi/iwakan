"""iwakan cache info / prune。"""
from __future__ import annotations

import time

import pytest

from iwakan import cli
from iwakan.cache import Cache


def _fill(path, ages):
    c = Cache(path)
    now = time.time()
    for i, age in enumerate(ages):
        c.set(f"k{i}", {"i": i})
        c._con.execute("UPDATE responses SET created = ? WHERE key = ?", (now - age, f"k{i}"))
    c._con.commit()
    return c


def test_prune_by_age_and_count(tmp_path):
    c = _fill(tmp_path / "c.sqlite3", [10, 3 * 86400, 40 * 86400, 50 * 86400])
    assert c.prune(older_than=30 * 86400, dry_run=True) == 2
    assert c.stats()["entries"] == 4
    assert c.prune(older_than=30 * 86400) == 2
    assert c.get("k2") is None and c.get("k0") == {"i": 0}
    assert c.prune(max_entries=1, vacuum=True) == 1
    assert c.get("k0") == {"i": 0} and c.get("k1") is None
    with pytest.raises(ValueError):
        c.prune()
    c.close()


def test_cli_cache_commands(tmp_path, capsys):
    f = tmp_path / "c.sqlite3"
    _fill(f, [10, 40 * 86400]).close()
    assert cli.main(["cache", "info", "--cache-file", str(f)]) == 0
    assert "2件" in capsys.readouterr().out
    assert cli.main(["cache", "prune", "--older-than", "30d", "--cache-file", str(f)]) == 0
    assert "1件を消しました" in capsys.readouterr().out
    assert cli.main(["cache", "prune", "--cache-file", str(f)]) == 2
    assert cli.main(["cache", "prune", "--older-than", "abc", "--cache-file", str(f)]) == 2
