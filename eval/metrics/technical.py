"""Technical (automated) evaluation metrics."""

from __future__ import annotations

from typing import Any


def accuracy(predictions: list[dict[str, Any]]) -> float:
    """Letter-match accuracy for MCQ cases."""
    mcq = [p for p in predictions if not p.get("is_open_ended")]
    if not mcq:
        return float("nan")
    correct = sum(1 for p in mcq if p.get("correct"))
    return correct / len(mcq)


def doi_validity_rate(predictions: list[dict[str, Any]]) -> float:
    """Fraction of cited DOIs that resolved successfully via CrossRef."""
    all_dois: list[bool] = []
    for p in predictions:
        for cite in p.get("citations") or []:
            if cite.get("doi"):
                all_dois.append(bool(cite.get("doi_valid")))
    if not all_dois:
        return float("nan")
    return sum(all_dois) / len(all_dois)


def hallucination_rate(predictions: list[dict[str, Any]]) -> float:
    dvr = doi_validity_rate(predictions)
    if dvr != dvr:  # nan check
        return float("nan")
    return 1.0 - dvr


def citation_sentence_match_rate(predictions: list[dict[str, Any]]) -> float:
    """Fraction of citations where the claimed sentence appears in the paper."""
    cites: list[bool] = []
    for p in predictions:
        for cite in p.get("citations") or []:
            if cite.get("doi") and cite.get("sentence_match") is not None:
                cites.append(bool(cite["sentence_match"]))
    if not cites:
        return float("nan")
    return sum(cites) / len(cites)


def tool_calls_to_stability(predictions: list[dict[str, Any]]) -> dict[str, float]:
    """Distribution of loop iterations across agentic predictions."""
    iters = [p.get("loop_iterations", 0) for p in predictions if p.get("agent") == "agentic"]
    if not iters:
        return {}
    return {
        "mean": sum(iters) / len(iters),
        "max": float(max(iters)),
        "min": float(min(iters)),
    }


def summarize(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(predictions),
        "accuracy": accuracy(predictions),
        "doi_validity_rate": doi_validity_rate(predictions),
        "hallucination_rate": hallucination_rate(predictions),
        "citation_sentence_match_rate": citation_sentence_match_rate(predictions),
        "tool_calls_to_stability": tool_calls_to_stability(predictions),
    }
