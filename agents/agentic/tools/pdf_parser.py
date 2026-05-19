"""Download and extract text from open-access PDFs."""

from __future__ import annotations

import io

import httpx

_MAX_PAGES = 8
_TIMEOUT = 20


async def fetch_text(url: str) -> str:
    """Download a PDF from *url* and extract text from the first 8 pages.

    Returns empty string on any failure — callers degrade gracefully to abstract-only.
    """
    if not url:
        return ""
    try:
        pdf_bytes = await _download(url)
        return _extract(pdf_bytes)
    except Exception:
        return ""


async def _download(url: str) -> bytes:
    async with httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=True) as client:
        resp = await client.get(url, headers={"User-Agent": "medagent-bench/0.1"})
        resp.raise_for_status()
        if "pdf" not in resp.headers.get("content-type", "").lower():
            raise ValueError("URL did not return a PDF")
        return resp.content


def _extract(pdf_bytes: bytes) -> str:
    import pdfplumber  # lazy import

    text_parts: list[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages[:_MAX_PAGES]:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)
