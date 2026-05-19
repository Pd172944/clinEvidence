"""Shared case schema and helper utilities for all data loaders."""

from __future__ import annotations

import re
from typing import TypedDict

_GUIDELINE_KEYWORDS = re.compile(
    r"\b(guideline|recommend|first-line|standard of care|approved|fda|"
    r"indication|contraindicated|trial|evidence)\b",
    re.IGNORECASE,
)

_SPECIALTY_MAP: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(cardio|heart|cardiac|myocard|coronary|atrial|ventricular)\b", re.I), "cardiology"),
    (re.compile(r"\b(onco|cancer|tumor|tumour|malignan|chemoth|leukemia|lymphoma)\b", re.I), "oncology"),
    (re.compile(r"\b(neuro|stroke|seizure|epilep|parkins|alzheim|dementia|brain)\b", re.I), "neurology"),
    (re.compile(r"\b(pulmo|lung|respiratory|asthma|copd|pneumon|bronch)\b", re.I), "pulmonology"),
    (re.compile(r"\b(gastro|liver|hepat|pancrea|bowel|colon|intestin|crohn)\b", re.I), "gastroenterology"),
    (re.compile(r"\b(nephro|renal|kidney|dialysis|glomerul)\b", re.I), "nephrology"),
    (re.compile(r"\b(endocrin|diabetes|diabetic|thyroid|adrenal|insulin|glucose)\b", re.I), "endocrinology"),
    (re.compile(r"\b(infect|bacterial|viral|antibiotic|sepsis|hiv|tuberc|malaria)\b", re.I), "infectious disease"),
    (re.compile(r"\b(rheuma|arthrit|lupus|autoimmun|vasculit|sjögren)\b", re.I), "rheumatology"),
    (re.compile(r"\b(ob|obstet|gynec|pregnan|fetal|neonatal|maternal)\b", re.I), "obstetrics/gynecology"),
    (re.compile(r"\b(pediatr|child|infant|neonate|adolesc)\b", re.I), "pediatrics"),
    (re.compile(r"\b(psychiatr|depression|anxiety|bipolar|schizophr|psychos)\b", re.I), "psychiatry"),
    (re.compile(r"\b(surg|operative|post-op|anastom|resect|laparosc)\b", re.I), "surgery"),
]


class Case(TypedDict):
    case_id: str
    source: str
    date_published: str
    question: str
    options: list[dict]
    gold_answer: str
    specialty: str
    guideline_sensitive: bool
    cutoff_risk: str
    is_open_ended: bool


def infer_specialty(text: str) -> str:
    for pattern, name in _SPECIALTY_MAP:
        if pattern.search(text):
            return name
    return "general"


def is_guideline_sensitive(text: str) -> bool:
    return bool(_GUIDELINE_KEYWORDS.search(text))


def cutoff_risk(date_str: str) -> str:
    """High risk if date is >= 2024-01-01 or unknown."""
    if not date_str:
        return "high"
    return "high" if date_str >= "2024-01-01" else "low"
