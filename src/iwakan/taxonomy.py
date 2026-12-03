"""分類表 (taxonomy.yaml) の読み込みと、判定対象の分類の絞り込み。"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Iterable

import yaml


@dataclass(frozen=True)
class Category:
    id: str
    name: str
    definition: str
    examples: tuple = ()
    rule: str = ""
    needs_context: bool = False
    enabled: bool = True


@dataclass
class Taxonomy:
    version: str
    categories: list[Category]
    groups: dict = field(default_factory=dict)
    severity: dict = field(default_factory=dict)
    uses: dict = field(default_factory=dict)
    rules: list = field(default_factory=list)

    @property
    def ids(self) -> list[str]:
        return [c.id for c in self.categories]

    def get(self, cid: str) -> Category:
        for c in self.categories:
            if c.id == cid:
                return c
        raise KeyError(cid)

    def active(
        self,
        *,
        only: Iterable[str] | None = None,
        skip: Iterable[str] | None = None,
        use: str | None = None,
        has_context: bool = True,
    ) -> tuple[list[Category], dict[str, str]]:
        """判定に使う分類と、使わない分類の理由を返す。

        理由: "disabled" (分類表で無効)、"only" / "skip" (オプション)、
        "use:<名前>" (用途の既定)、"no_context" (context がない)。
        """
        only_set = {s.strip().upper() for s in only} if only else None
        skip_set = {s.strip().upper() for s in skip} if skip else set()
        unknown = ((only_set or set()) | skip_set) - set(self.ids)
        if unknown:
            raise ValueError(f"分類表にないIDです: {', '.join(sorted(unknown))}")
        use_disabled: set[str] = set()
        if use:
            if use not in self.uses:
                raise ValueError(f"用途 {use!r} は分類表にありません ({', '.join(self.uses)})")
            use_disabled = set(self.uses[use].get("disabled", []))

        active: list[Category] = []
        skipped: dict[str, str] = {}
        for c in self.categories:
            if not c.enabled:
                skipped[c.id] = "disabled"
            elif only_set is not None and c.id not in only_set:
                skipped[c.id] = "only"
            elif c.id in skip_set:
                skipped[c.id] = "skip"
            elif c.id in use_disabled and not (only_set and c.id in only_set):
                skipped[c.id] = f"use:{use}"
            elif c.needs_context and not has_context:
                skipped[c.id] = "no_context"
            else:
                active.append(c)
        return active, skipped


def _from_dict(d: dict) -> Taxonomy:
    cats = []
    seen = set()
    for raw in d.get("categories", []):
        cid = str(raw["id"]).upper()
        if cid in seen:
            raise ValueError(f"分類IDが重複しています: {cid}")
        seen.add(cid)
        cats.append(
            Category(
                id=cid,
                name=raw["name"],
                definition=raw.get("definition", ""),
                examples=tuple(raw.get("examples", []) or []),
                rule=raw.get("rule", "") or "",
                needs_context=bool(raw.get("needs_context", False)),
                enabled=bool(raw.get("enabled", True)),
            )
        )
    if not cats:
        raise ValueError("分類表に分類がありません")
    return Taxonomy(
        version=str(d.get("version", "custom")),
        categories=cats,
        groups=d.get("groups", {}) or {},
        severity={int(k): v for k, v in (d.get("severity", {}) or {}).items()},
        uses=d.get("uses", {}) or {},
        rules=d.get("rules", []) or [],
    )


def load_taxonomy(path: str | Path | None = None) -> Taxonomy:
    """分類表を読む。path を省くと同梱の taxonomy.yaml を使う。"""
    if path is None:
        text = resources.files("iwakan.resources").joinpath("taxonomy.yaml").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    return _from_dict(yaml.safe_load(text))
