"""Loader for HealthBench Professional (openai/healthbench on HuggingFace)."""

from __future__ import annotations

import json
from typing import Iterator

from data.schema import Case, infer_specialty, is_guideline_sensitive, cutoff_risk


def load() -> Iterator[Case]:
    """Yield normalized Case dicts from HealthBench Professional subset."""
    from datasets import load_dataset

    # The professional split name may vary; fall back gracefully.
    try:
        ds = load_dataset("openai/healthbench", split="test")
    except Exception:
        ds = load_dataset("openai/healthbench", split="train")

    for i, row in enumerate(ds):
        # HealthBench uses a 'prompt' field that is a list of message dicts
        prompt_raw = row.get("prompt") or []
        if isinstance(prompt_raw, list):
            question = " ".join(
                m.get("content", "") for m in prompt_raw if m.get("role") == "user"
            )
        else:
            question = str(prompt_raw)

        # ideal_completions is a list of acceptable answer strings
        ideal = row.get("ideal_completions") or []
        gold = ideal[0] if ideal else ""

        # rubric is a list of dicts with 'criterion' and 'points'
        rubric = row.get("rubric") or []

        # Store rubric serialized in gold_answer for open-ended grading
        if rubric and not gold:
            gold = json.dumps(rubric)

        yield Case(
            case_id=f"healthbench_pro-{i}",
            source="healthbench_pro",
            date_published="",
            question=question,
            options=[],
            gold_answer=gold,
            specialty=infer_specialty(question),
            guideline_sensitive=is_guideline_sensitive(question),
            cutoff_risk=cutoff_risk(""),
            is_open_ended=True,
        )
