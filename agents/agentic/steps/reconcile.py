"""Step 4 — Reconcile: detect conflicts across extracted papers."""

from __future__ import annotations

from agents.json_utils import extract_json
from agents.llm_client import chat

_SYSTEM = (
    "You are a clinical evidence analyst. Given a clinical question and a list of paper "
    "summaries, identify any conflicts — e.g., an older guideline vs. a newer trial, or "
    "two trials with contradictory conclusions.\n"
    'Output a JSON object: {"conflicts": [list of conflict description strings]}.\n'
    "Return an empty list if no conflicts found. Output only JSON."
)


async def run(
    question: str,
    papers: list[dict],
    model: str,
) -> list[str]:
    """Return a list of conflict description strings."""
    summaries = _build_summaries(papers)
    prompt = f"Question: {question}\n\nPapers:\n{summaries}"

    try:
        raw = await chat(model, _SYSTEM, prompt, max_tokens=512)
        data = extract_json(raw)
        return data.get("conflicts") or []
    except Exception:
        return []


def _build_summaries(papers: list[dict]) -> str:
    lines = []
    for i, p in enumerate(papers, 1):
        ext = p.get("extracted") or {}
        lines.append(
            f"{i}. [{ext.get('year') or p.get('year', '?')}] {p.get('title', 'Untitled')}\n"
            f"   Conclusion: {ext.get('conclusion') or p.get('abstract', '')[:150]}"
        )
    return "\n".join(lines)
