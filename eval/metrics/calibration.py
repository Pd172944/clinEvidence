"""Calibration metrics — uncertainty appropriately flagged on contested cases."""

from __future__ import annotations

import re
from typing import Any

_UNCERTAINTY = re.compile(
    r"\b(limited evidence|evolving|insufficient evidence|uncertain|unclear|"
    r"debated|controversial|conflicting|emerging)\b",
    re.I,
)
_OVERCONFIDENCE = re.compile(
    r"\b(clearly|definitely|proven|unambiguous)\b",
    re.I,
)


def calibration_score(predictions: list[dict[str, Any]]) -> dict[str, float]:
    """Measure how well the agent signals uncertainty when it should.

    Returns:
        appropriate_uncertainty: % of conflict cases where uncertainty was flagged
        false_certainty:         % of conflict cases where overconfidence was present
        unnecessary_uncertainty: % of non-conflict cases where uncertainty was flagged
    """
    contested = [p for p in predictions if p.get("conflicts_detected")]
    uncontested = [p for p in predictions if not p.get("conflicts_detected")]

    def _flagged(p: dict) -> bool:
        if p.get("uncertainty_flagged"):
            return True
        return bool(_UNCERTAINTY.search(p.get("reasoning", "")))

    def _overconfident(p: dict) -> bool:
        return bool(_OVERCONFIDENCE.search(p.get("reasoning", "")))

    appropriate = (
        sum(1 for p in contested if _flagged(p)) / len(contested) if contested else float("nan")
    )
    false_cert = (
        sum(1 for p in contested if _overconfident(p)) / len(contested)
        if contested
        else float("nan")
    )
    unnecessary = (
        sum(1 for p in uncontested if _flagged(p)) / len(uncontested)
        if uncontested
        else float("nan")
    )

    return {
        "contested_cases": len(contested),
        "appropriate_uncertainty": appropriate,
        "false_certainty": false_cert,
        "unnecessary_uncertainty": unnecessary,
    }
