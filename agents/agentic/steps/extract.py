"""Step 3 — Extract: pull structured evidence from top papers via LLM."""

from __future__ import annotations

from agents.json_utils import extract_json
from agents.llm_client import chat

_SYSTEM = (
    "You are a clinical evidence extractor. Given a paper's title, abstract, and optionally "
    "its full text, extract the following as a JSON object:\n"
    "  primary_outcome: str\n"
    "  p_value: str\n"
    "  effect_size: str  (HR / OR / RR with 95% CI)\n"
    "  sample_size: str\n"
    "  inclusion_criteria: str\n"
    "  conclusion: str\n"
    "  doi: str\n"
    "  year: str\n"
    "  journal: str\n"
    "Output only valid JSON. Use empty string for unknown fields."
)

_MAX_TEXT_CHARS = 6000  # cap to avoid huge prompts


async def run(
    papers: list[dict],
    model: str,
    top_n: int = 5,
) -> list[dict]:
    """Extract structured evidence from top_n papers."""
    from agents.agentic.tools.pdf_parser import fetch_text

    results = []
    for paper in papers[:top_n]:
        pdf_text = ""
        if paper.get("pdf_url"):
            pdf_text = await fetch_text(paper["pdf_url"])

        extracted = await _extract_one(paper, pdf_text, model)
        results.append({**paper, "extracted": extracted})

    return results


async def _extract_one(paper: dict, pdf_text: str, model: str) -> dict:
    body = (
        f"Title: {paper.get('title', '')}\n"
        f"Abstract: {paper.get('abstract', '')}\n"
    )
    if pdf_text:
        body += f"Full text (excerpt):\n{pdf_text[:_MAX_TEXT_CHARS]}"

    try:
        raw = await chat(model, _SYSTEM, body, max_tokens=512)
        return extract_json(raw)
    except Exception:
        return {
            "primary_outcome": "",
            "p_value": "",
            "effect_size": "",
            "sample_size": "",
            "inclusion_criteria": "",
            "conclusion": paper.get("abstract", "")[:200],
            "doi": paper.get("doi", ""),
            "year": str(paper.get("year", "")),
            "journal": paper.get("journal", ""),
        }
