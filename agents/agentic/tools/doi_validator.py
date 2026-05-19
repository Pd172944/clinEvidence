"""DOI validation via CrossRef API — critical for catching hallucinated citations."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

_CROSSREF = "https://api.crossref.org/works"
_HEADERS = {"User-Agent": "medagent-bench/0.1 (mailto:user@example.com)"}


async def validate(doi: str) -> dict[str, Any]:
    """Validate a single DOI against CrossRef.

    Returns ``{valid, title, year, error}``.
    """
    if not doi or not doi.strip():
        return {"valid": False, "title": "", "year": "", "error": "empty DOI"}
    try:
        return await _fetch(doi.strip())
    except Exception as exc:
        return {"valid": False, "title": "", "year": "", "error": str(exc)}


async def validate_batch(dois: list[str]) -> list[dict[str, Any]]:
    """Validate a list of DOIs concurrently."""
    return list(await asyncio.gather(*[validate(doi) for doi in dois]))


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
async def _fetch(doi: str) -> dict[str, Any]:
    url = f"{_CROSSREF}/{doi}"
    async with httpx.AsyncClient(timeout=10, headers=_HEADERS) as client:
        resp = await client.get(url)
        if resp.status_code == 404:
            return {"valid": False, "title": "", "year": "", "error": "DOI not found"}
        resp.raise_for_status()
        data = resp.json().get("message", {})

    title_list = data.get("title") or []
    title = title_list[0] if title_list else ""

    published = data.get("published", {}).get("date-parts", [[""]])
    year = str(published[0][0]) if published and published[0] else ""

    return {"valid": True, "title": title, "year": year, "error": None}
