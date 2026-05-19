"""Semantic Scholar Graph API wrapper."""

from __future__ import annotations

import os
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

_BASE = "https://api.semanticscholar.org/graph/v1"
_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")

_FIELDS = "title,abstract,year,journal,externalIds,openAccessPdf,authors"


async def search(query: str, max_results: int = 20) -> list[dict[str, Any]]:
    """Search Semantic Scholar and return normalized paper metadata dicts.

    Returns empty list on failure.
    """
    try:
        return await _paper_search(query, max_results)
    except Exception:
        return []


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
async def _paper_search(query: str, limit: int) -> list[dict[str, Any]]:
    headers: dict[str, str] = {}
    if _API_KEY:
        headers["x-api-key"] = _API_KEY

    params = {"query": query, "limit": limit, "fields": _FIELDS}

    async with httpx.AsyncClient(timeout=20, headers=headers) as client:
        resp = await client.get(f"{_BASE}/paper/search", params=params)
        resp.raise_for_status()
        data = resp.json()

    papers = []
    for r in data.get("data", []):
        ext_ids = r.get("externalIds") or {}
        doi = ext_ids.get("DOI", "")
        pmid = ext_ids.get("PubMed", "")
        oap = r.get("openAccessPdf") or {}
        pdf_url = oap.get("url", "")

        journal_obj = r.get("journal") or {}
        journal = journal_obj.get("name", "") if isinstance(journal_obj, dict) else str(journal_obj)

        papers.append(
            {
                "pmid": pmid,
                "title": r.get("title", ""),
                "abstract": r.get("abstract") or "",
                "year": str(r.get("year") or ""),
                "journal": journal,
                "doi": doi,
                "source": "semantic_scholar",
                "pdf_url": pdf_url,
            }
        )
    return papers
