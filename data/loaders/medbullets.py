"""Loader for MedBullets Op4 and Op5.

Primary sources (in order of preference):
  - LangAGI-Lab/medbullets_op5  (308 rows, op5 schema: opa–ope + answer_idx)
  - meoconxinhxan/Medical-Eval-MedBullets_op4  (308 rows, op4 schema: options dict + answer_idx)
"""

from __future__ import annotations

from typing import Iterator

from data.schema import Case, infer_specialty, is_guideline_sensitive, cutoff_risk

_OP5_COLS = ["opa", "opb", "opc", "opd", "ope"]
_KEY_LETTERS = ["A", "B", "C", "D", "E"]

# Dataset configs: (hf_name, split, schema_type)
_SOURCES = [
    ("LangAGI-Lab/medbullets_op5", "train", "op5"),
    ("meoconxinhxan/Medical-Eval-MedBullets_op4", "train", "op4_dict"),
]


def load(variants: tuple[str, ...] = ("op5", "op4")) -> Iterator[Case]:
    """Yield normalized Case dicts from MedBullets."""
    from datasets import load_dataset

    global_idx = 0
    loaded_any = False

    for hf_name, split, schema in _SOURCES:
        try:
            ds = load_dataset(hf_name, split=split)
        except Exception:
            continue

        loaded_any = True
        for row in ds:
            question = str(row.get("question") or "")
            explanation = str(row.get("explanation") or row.get("exp") or "")

            if schema == "op5":
                options = [
                    {"key": _KEY_LETTERS[j], "text": str(row.get(col) or "")}
                    for j, col in enumerate(_OP5_COLS)
                    if row.get(col)
                ]
            else:
                # op4_dict: options is a dict {"A": "...", "B": "...", ...}
                raw = row.get("options") or {}
                options = [{"key": k, "text": str(v)} for k, v in raw.items()]

            # answer_idx is the correct letter ("A", "B", etc.)
            gold = str(row.get("answer_idx") or "").strip().upper()

            yield Case(
                case_id=f"medbullets-{global_idx}",
                source="medbullets",
                date_published="",
                question=question,
                options=options,
                gold_answer=gold,
                specialty=infer_specialty(question + " " + explanation),
                guideline_sensitive=is_guideline_sensitive(question + " " + explanation),
                cutoff_risk=cutoff_risk(""),
                is_open_ended=False,
            )
            global_idx += 1

    if not loaded_any:
        raise RuntimeError("No MedBullets dataset could be loaded from HuggingFace.")
