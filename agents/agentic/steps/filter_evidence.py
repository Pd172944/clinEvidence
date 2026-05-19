"""Step 2 — Filter: score papers by evidence hierarchy, return top N."""

from __future__ import annotations

import re

_LEVEL_PATTERNS: list[tuple[re.Pattern, float]] = [
    (re.compile(r"\b(meta-analysis|systematic review)\b", re.I), 5.0),
    (re.compile(r"\b(randomized controlled trial|rct|randomized trial)\b", re.I), 4.0),
    (re.compile(r"\b(cohort|observational|prospective)\b", re.I), 3.0),
    (re.compile(r"\b(case.control)\b", re.I), 2.0),
    (re.compile(r"\b(case series|case report|review)\b", re.I), 1.0),
]


def run(papers: list[dict], top_n: int = 10) -> list[dict]:
    """Score and rank papers by evidence hierarchy; return top_n."""
    scored = [_score(p) for p in papers]
    scored.sort(key=lambda x: x["_evidence_score"], reverse=True)
    return scored[:top_n]


def _score(paper: dict) -> dict:
    text = f"{paper.get('title', '')} {paper.get('abstract', '')}".lower()
    score = 0.0
    for pattern, pts in _LEVEL_PATTERNS:
        if pattern.search(text):
            score = max(score, pts)
            break  # take highest matching tier only

    # Recency bonus: +0.1 per year after 2020
    year = paper.get("year")
    try:
        yr = int(str(year)[:4])
        if yr > 2020:
            score += (yr - 2020) * 0.1
    except (TypeError, ValueError):
        pass

    return {**paper, "_evidence_score": round(score, 2)}
