"""Step 1 — Search: generate MeSH/Boolean query and fetch paper metadata."""

from __future__ import annotations

from agents.json_utils import extract_json
from agents.llm_client import chat

_SYSTEM = (
    "You are a clinical research librarian. Given a clinical question, output a JSON object "
    "with two fields:\n"
    '  "mesh_terms": list[str]  — relevant MeSH terms\n'
    '  "pubmed_query": str      — a valid PubMed Boolean query string\n'
    "Output only the JSON, no explanation."
)


async def run(
    question: str,
    model: str,
    iteration: int = 0,
) -> list[dict]:
    """Generate search queries then fetch papers from PubMed + Semantic Scholar.

    iteration > 0 broadens the query to find more evidence on retry.
    """
    from agents.agentic.tools.pubmed import search as pubmed_search
    from agents.agentic.tools.semantic_scholar import search as ss_search

    query_json = await _generate_query(question, model, iteration)
    pubmed_query = query_json.get("pubmed_query", question)

    pubmed_results = await pubmed_search(pubmed_query)
    ss_results = await ss_search(question)

    # Deduplicate by DOI, preferring entries with pdf_url
    seen: dict[str, dict] = {}
    for paper in pubmed_results + ss_results:
        doi = (paper.get("doi") or "").lower()
        key = doi if doi else paper.get("title", "")[:80].lower()
        if key not in seen or (not seen[key].get("pdf_url") and paper.get("pdf_url")):
            seen[key] = paper

    return list(seen.values())


async def _generate_query(question: str, model: str, iteration: int) -> dict:
    broadening_hint = (
        "\nNote: the previous search was too narrow. Broaden the query with more general terms."
        if iteration > 0
        else ""
    )
    try:
        raw = await chat(model, _SYSTEM, question + broadening_hint, max_tokens=512)
        return extract_json(raw)
    except Exception:
        return {"pubmed_query": question, "mesh_terms": []}
