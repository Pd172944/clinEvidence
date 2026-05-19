"""Loader for MedQA USMLE (GBaker/MedQA-USMLE-4-options on HuggingFace).

Uses the standard Parquet-format mirror instead of the bigbio loading-script
version, which is no longer supported by the datasets library.
"""

from __future__ import annotations

from typing import Iterator

from data.schema import Case, infer_specialty, is_guideline_sensitive, cutoff_risk

_KEY_LETTERS = ["A", "B", "C", "D"]


def load() -> Iterator[Case]:
    """Yield normalized Case dicts from MedQA (USMLE Step 1/2/3)."""
    from datasets import load_dataset

    # GBaker/MedQA-USMLE-4-options is a plain Parquet dataset — no loading script.
    # Fields: question, options (dict {"A": "...", "B": "...", ...}), answer_idx, answer
    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="train")

    for i, row in enumerate(ds):
        question = str(row.get("question") or "")

        raw_options = row.get("options") or {}
        if isinstance(raw_options, dict):
            options = [{"key": k, "text": str(v)} for k, v in raw_options.items()]
        else:
            # Fallback: list of strings
            options = [{"key": _KEY_LETTERS[j], "text": str(v)} for j, v in enumerate(raw_options)]

        # 'answer' holds the correct option text; 'answer_idx' holds the letter
        gold = str(row.get("answer_idx") or row.get("answer") or "")

        yield Case(
            case_id=f"medqa-{i}",
            source="medqa",
            date_published="",
            question=question,
            options=options,
            gold_answer=gold,
            specialty=infer_specialty(question),
            guideline_sensitive=is_guideline_sensitive(question),
            cutoff_risk=cutoff_risk(""),
            is_open_ended=False,
        )
