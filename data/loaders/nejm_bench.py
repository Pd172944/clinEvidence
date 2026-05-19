"""Loader for NEJM-Bench (medicalsphere/nejm-bench on HuggingFace).

NOTE: The HuggingFace dataset does not include gold answers — it is a visual
image challenge where the ground truth requires the clinical image.  Cases
loaded here will have an empty ``gold_answer`` and are only useful for
citation-quality and calibration analysis, not accuracy benchmarking.
"""

from __future__ import annotations

import re
from typing import Iterator

from data.schema import Case, infer_specialty, is_guideline_sensitive, cutoff_risk

_GUIDELINE_KEYWORDS = {
    "guideline", "recommend", "first-line", "standard of care",
    "approved", "fda", "indication", "contraindicated", "trial", "evidence",
}


def load(after_date: str | None = None) -> Iterator[Case]:
    """Yield normalized Case dicts from NEJM-Bench.

    Args:
        after_date: ISO date string (e.g. "2024-01-01").  When provided, only
                    cases with ``date >= after_date`` are returned.
    """
    from datasets import load_dataset  # lazy import — avoids slow startup when unused

    ds = load_dataset("medicalsphere/nejm-bench", split="train")

    for i, row in enumerate(ds):
        date_str: str = row.get("date") or ""

        if after_date and date_str and date_str < after_date:
            continue

        # Options arrive as a list of dicts like {"key": "A", "text": "..."}
        raw_options = row.get("options") or []
        options = [
            {"key": str(opt.get("key", "")), "text": str(opt.get("text", ""))}
            for opt in raw_options
        ]

        question = str(row.get("context") or "")

        # Gold answer: first option key that contains "(correct)" or similar marker;
        # NEJM-Bench stores the correct option text — we find its key.
        gold = _find_gold(row, options)

        yield Case(
            case_id=f"nejm_bench-{i}",
            source="nejm_bench",
            date_published=date_str,
            question=question,
            options=options,
            gold_answer=gold,
            specialty=infer_specialty(question),
            guideline_sensitive=is_guideline_sensitive(question),
            cutoff_risk=cutoff_risk(date_str),
            is_open_ended=False,
        )


def _find_gold(row: dict, options: list[dict]) -> str:
    """Best-effort extraction of the correct answer letter from a NEJM-Bench row."""
    # Try dedicated 'answer' or 'correct_answer' fields first
    for field in ("answer", "correct_answer", "label"):
        val = row.get(field)
        if val is not None:
            return str(val).strip()

    # Fall back to scanning option text for a correctness marker
    for opt in options:
        if re.search(r"\(correct\)", opt.get("text", ""), re.IGNORECASE):
            return opt["key"]

    return ""
