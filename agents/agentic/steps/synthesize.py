"""Step 5 — Synthesize: produce the final structured recommendation."""

from __future__ import annotations

from agents.json_utils import extract_json
from agents.llm_client import chat

_SYSTEM = (
    "You are a senior clinical physician synthesizing evidence to answer a medical question. "
    "Given the question, extracted paper evidence, and any detected conflicts, produce a "
    "final recommendation as a JSON object with these fields:\n"
    "  answer: str               — letter (A–E) for MCQ, or free text for open-ended\n"
    "  reasoning: str            — detailed clinical reasoning\n"
    "  confidence: float         — 0.0–1.0\n"
    "  uncertainty_flagged: bool — true if evidence is contested or limited\n"
    "  dissenting_evidence: str  — summary of contradicting evidence, or empty string\n"
    "  citations: list[dict]     — each with 'doi', 'claim' (the specific claim it supports)\n"
    "  recommendation_strength: str — 'strong' | 'moderate' | 'weak' | 'insufficient evidence'\n"
    "Output only valid JSON."
)


async def run(
    question: str,
    papers: list[dict],
    conflicts: list[str],
    model: str,
    is_open_ended: bool = False,
    options: list[dict] | None = None,
) -> dict:
    """Return the synthesized recommendation dict."""
    prompt = _build_prompt(question, papers, conflicts, is_open_ended, options or [])

    try:
        raw = await chat(model, _SYSTEM, prompt, max_tokens=1024)
        result = extract_json(raw)
    except Exception as exc:
        result = {
            "answer": "",
            "reasoning": "",
            "confidence": 0.0,
            "uncertainty_flagged": True,
            "dissenting_evidence": "",
            "citations": [],
            "recommendation_strength": "insufficient evidence",
            "_error": str(exc),
        }

    return result


def _build_prompt(
    question: str,
    papers: list[dict],
    conflicts: list[str],
    is_open_ended: bool,
    options: list[dict],
) -> str:
    parts = [f"Question: {question}"]

    if is_open_ended:
        parts.append("(Open-ended — provide a detailed free-text answer.)")
    else:
        if options:
            parts.append("Answer choices:")
            for opt in options:
                parts.append(f"  {opt['key']}. {opt['text']}")
        parts.append("(MCQ — your 'answer' field must be the EXACT letter from the choices above.)")

    if papers:
        parts.append("\nEvidence:")
        for i, p in enumerate(papers[:5], 1):
            ext = p.get("extracted") or {}
            doi = ext.get("doi") or p.get("doi", "")
            conclusion = ext.get("conclusion") or p.get("abstract", "")[:200]
            effect = ext.get("effect_size", "")
            parts.append(
                f"  [{i}] {p.get('title', '')} ({ext.get('year') or p.get('year', '?')})"
                f"\n       DOI: {doi}"
                f"\n       Effect: {effect}"
                f"\n       Conclusion: {conclusion}"
            )

    if conflicts:
        parts.append("\nDetected conflicts:")
        for c in conflicts:
            parts.append(f"  - {c}")

    return "\n".join(parts)
