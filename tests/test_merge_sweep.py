"""merge_votes の走査を減らしても、まとめ方は前と同じ。"""
from __future__ import annotations

import random

from iwakan.judge import MERGE_MIN_OVERLAP, _group_findings, _overlap_ratio
from iwakan.schema import Finding, Result


def _reference_groups(results):
    """走査を減らす前の実装 (全グループと比べる)。"""
    items = [(f, i) for i, r in enumerate(results) for f in r.findings]
    items.sort(key=lambda t: (t[0].start, -(t[0].end - t[0].start), t[1]))
    groups = []
    for f, ji in items:
        best, best_score = None, 0.0
        for g in groups:
            ratios = [_overlap_ratio(f, gf) for gf, _ in g]
            if min(ratios) >= MERGE_MIN_OVERLAP and sum(ratios) / len(ratios) > best_score:
                best, best_score = g, sum(ratios) / len(ratios)
        if best is None:
            groups.append([(f, ji)])
        else:
            best.append((f, ji))
    return groups


def _f(s, e, cat="L1"):
    return Finding(start=s, end=e, quote="x" * (e - s), category=cat, severity=2, reason="r",
                   suggestion="s", confidence=0.5, votes=None)


def test_sweep_matches_reference_on_random_spans():
    rng = random.Random(7)
    for _ in range(200):
        results = []
        for _ in range(3):
            fs = []
            for _ in range(rng.randint(0, 12)):
                s = rng.randint(0, 80)
                fs.append(_f(s, s + rng.randint(1, 15), rng.choice(["L1", "R1", "S1"])))
            results.append(Result("t" * 100, None, fs, {}))
        got = [[(id(f), ji) for f, ji in g] for g in _group_findings(results)]
        ref = [[(id(f), ji) for f, ji in g] for g in _reference_groups(results)]
        assert got == ref
