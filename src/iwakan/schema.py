"""出力の型と JSON スキーマ。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "0.1"


@dataclass
class Finding:
    start: int  # Unicode コードポイント単位、半開区間
    end: int
    quote: str  # text[start:end] と一致する
    category: str
    severity: int  # 1〜3
    reason: str
    suggestion: str = ""
    confidence: float | None = None
    votes: list[str] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    text: str
    context: str | None
    findings: list[Finding]
    meta: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.text)

    @property
    def density_per_1k(self) -> float:
        return density_per_1k(self.findings, self.length)

    @property
    def summary(self) -> dict:
        by_cat: dict[str, int] = {}
        for f in self.findings:
            by_cat[f.category] = by_cat.get(f.category, 0) + 1
        return {
            "count": len(self.findings),
            "density_per_1k": self.density_per_1k,
            "by_category": by_cat,
            "max_severity": max((f.severity for f in self.findings), default=0),
        }

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "text_sha256": hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
            "length": self.length,
            "context": self.context,
            "findings": [f.to_dict() for f in self.findings],
            "summary": self.summary,
            "meta": self.meta,
        }

    def to_json(self, **kw: Any) -> str:
        kw.setdefault("ensure_ascii", False)
        return json.dumps(self.to_dict(), **kw)


@dataclass
class CompareResult:
    a: Result
    b: Result
    winner: str  # "a" / "b" / "tie" (2通りの順で尋ねた答えが一致したとき)
    length_ratio: float
    order_votes: list[str]  # 2通りの順で尋ねた答え ("a" / "b" / "tie")
    warnings: list[str] = field(default_factory=list)
    density_winner: str = "tie"  # 単独診断の密度が低い方 ("a" / "b" / "tie")。主な結果

    @property
    def density_a(self) -> float:
        return self.a.density_per_1k

    @property
    def density_b(self) -> float:
        return self.b.density_per_1k

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "a": self.a.to_dict(),
            "b": self.b.to_dict(),
            "density_winner": self.density_winner,
            "density_a": self.density_a,
            "density_b": self.density_b,
            "winner": self.winner,
            "length_ratio": self.length_ratio,
            "order_votes": self.order_votes,
            "warnings": self.warnings,
        }

    def to_json(self, **kw: Any) -> str:
        kw.setdefault("ensure_ascii", False)
        return json.dumps(self.to_dict(), **kw)


def density_per_1k(findings: list[Finding], length: int) -> float:
    """重さで重み付けした指摘数 ÷ 文字数 × 1000 (小数第1位で丸める)。"""
    if length <= 0:
        return 0.0
    return round(sum(f.severity for f in findings) / length * 1000, 1)


def judge_output_schema(category_ids: list[str]) -> dict:
    """ジャッジに返させる JSON のスキーマ。位置は数えさせず、引用させる。"""
    return {
        "type": "object",
        "properties": {
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "quote": {"type": "string", "description": "該当箇所を本文から一字一句そのまま引用する"},
                        "category": {"type": "string", "enum": list(category_ids)},
                        "severity": {"type": "integer", "enum": [1, 2, 3]},
                        "reason": {"type": "string"},
                        "suggestion": {"type": "string", "description": "引用した箇所だけを置き換える修正例。削除でよければ空文字"},
                        "confidence": {"type": "number"},
                    },
                    "required": ["quote", "category", "severity", "reason", "suggestion", "confidence"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["findings"],
        "additionalProperties": False,
    }


PREFERENCE_SCHEMA = {
    "type": "object",
    "properties": {"more_natural": {"type": "string", "enum": ["first", "second", "tie"]}},
    "required": ["more_natural"],
    "additionalProperties": False,
}


# 出力全体のスキーマ (ドキュメントと検証用)
RESULT_JSON_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "iwakan result",
    "type": "object",
    "required": ["schema_version", "text_sha256", "length", "context", "findings", "summary", "meta"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "text_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "length": {"type": "integer", "minimum": 0},
        "context": {"type": ["string", "null"]},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["start", "end", "quote", "category", "severity", "reason", "suggestion", "confidence", "votes"],
                "properties": {
                    "start": {"type": "integer", "minimum": 0},
                    "end": {"type": "integer", "minimum": 0},
                    "quote": {"type": "string"},
                    "category": {"type": "string"},
                    "severity": {"type": "integer", "enum": [1, 2, 3]},
                    "reason": {"type": "string"},
                    "suggestion": {"type": "string"},
                    "confidence": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
                    "votes": {"type": ["array", "null"], "items": {"type": "string"}},
                },
            },
        },
        "summary": {
            "type": "object",
            "required": ["count", "density_per_1k", "by_category", "max_severity"],
        },
        "meta": {"type": "object"},
    },
}
