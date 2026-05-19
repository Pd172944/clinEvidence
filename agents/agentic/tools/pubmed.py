"""PubMed E-utilities wrapper (esearch + esummary)."""

from __future__ import annotations

import os
import asyncio
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_API_KEY = os.getenv("NCBI_API_KEY", "")
_RATE_LIMIT = 10 if _API_KEY else 3   # requests per second
_SEMAPHORE = asyncio.Semaphore(_RATE_LIMIT)


async def search(query: str, max_results: int = 20) -> list[dict[str, Any]]:
    """Search PubMed and return normalized paper metadata dicts.

    Returns an empty list on any failure.
    """
    try:
        pmids = await _esearch(query, max_results)
        if not pmids:
            return []
        return await _esummary(pmids)
    except Exception:
        return []


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
async def _esearch(query: str, retmax: int) -> list[str]:
    params: dict[str, Any] = {
        "db": "pubmed",
        "term": query,
        "retmax": retmax,
        "retmode": "json",
    }
    if _API_KEY:
        params["api_key"] = _API_KEY

    async with _SEMAPHORE:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(f"{_BASE}/esearch.fcgi", params=params)
            resp.raise_for_status()
            data = resp.json()
            return data.get("esearchresult", {}).get("idlist", [])


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
async def _esummary(pmids: list[str]) -> list[dict[str, Any]]:
    params: dict[str, Any] = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "json",
    }
    if _API_KEY:
        params["api_key"] = _API_KEY

    async with _SEMAPHORE:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(f"{_BASE}/esummary.fcgi", params=params)
            resp.raise_for_status()
            data = resp.json()
            uids = data.get("result", {}).get("uids", [])
            results = data.get("result", {})

    papers = []
    for uid in uids:
        r = results.get(uid, {})
        doi = next(
            (
                aid["value"]
                for aid in r.get("articleids", [])
                if aid.get("idtype") == "doi"
            ),
            "",
        )
        papers.append(
            {
                "pmid": uid,
                "title": r.get("title", ""),
                "abstract": "",   # esummary doesn't include abstract; use efetch if needed
                "year": str(r.get("pubdate", ""))[:4],
                "journal": r.get("fulljournalname", r.get("source", "")),
                "doi": doi,
                "source": "pubmed",
                "pdf_url": "",
            }
        )
    return papers
