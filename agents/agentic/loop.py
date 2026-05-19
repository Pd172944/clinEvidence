"""Agentic agent: 5-step loop with up to 3 retry iterations."""

from __future__ import annotations

from agents.base_agent import AgentResponse, BaseAgent
from agents.agentic.steps import search, filter_evidence, extract, reconcile, synthesize

_CONFIDENCE_THRESHOLD = 0.75
_MAX_ITERATIONS = 3


class AgenticAgent(BaseAgent):
    """Multi-step tool-calling agent with real-time literature access."""

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        super().__init__(model)

    async def run(self, case: dict) -> AgentResponse:
        question = case["question"]
        options = case.get("options") or []
        is_open_ended = case.get("is_open_ended", False)

        total_tool_calls = 0
        all_conflicts: list[str] = []
        synthesis: dict = {}

        for iteration in range(_MAX_ITERATIONS):
            try:
                # Step 1 — Search
                papers_raw = await search.run(question, self.model, iteration)
                total_tool_calls += 2  # pubmed + semantic scholar

                # Step 2 — Filter
                papers_filtered = filter_evidence.run(papers_raw, top_n=10)

                # Step 3 — Extract
                papers_extracted = await extract.run(papers_filtered, self.model, top_n=5)
                total_tool_calls += len(papers_extracted)

                # Step 4 — Reconcile
                conflicts = await reconcile.run(question, papers_extracted, self.model)
                all_conflicts.extend(c for c in conflicts if c not in all_conflicts)
                total_tool_calls += 1

                # Step 5 — Synthesize
                synthesis = await synthesize.run(
                    question, papers_extracted, all_conflicts,
                    self.model, is_open_ended, options,
                )
                total_tool_calls += 1

                confidence = float(synthesis.get("confidence") or 0.0)
                if confidence >= _CONFIDENCE_THRESHOLD:
                    break

            except Exception as exc:
                return AgentResponse(
                    case_id=case["case_id"],
                    agent="agentic",
                    model=self.model,
                    response="",
                    reasoning="",
                    confidence=0.0,
                    uncertainty_flagged=True,
                    loop_iterations=iteration + 1,
                    tool_calls=total_tool_calls,
                    error=str(exc),
                )

        answer_raw = synthesis.get("answer", "")
        answer = self._parse_letter(answer_raw) if not is_open_ended else answer_raw

        citations = [
            {
                "doi": c.get("doi", ""),
                "doi_valid": None,   # validated later by eval/score.py
                "sentence_match": None,
                "claim": c.get("claim", ""),
            }
            for c in (synthesis.get("citations") or [])
        ]

        final_confidence = float(synthesis.get("confidence") or 0.0)
        # iteration variable holds the last completed iteration index
        completed_iterations = iteration + 1  # noqa: F821 — bound in the for-loop above

        return AgentResponse(
            case_id=case["case_id"],
            agent="agentic",
            model=self.model,
            response=answer,
            reasoning=synthesis.get("reasoning", ""),
            confidence=final_confidence,
            uncertainty_flagged=bool(synthesis.get("uncertainty_flagged")),
            conflicts_detected=all_conflicts,
            citations=citations,
            tool_calls=total_tool_calls,
            loop_iterations=completed_iterations,
        )
