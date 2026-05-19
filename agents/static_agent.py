"""Static agent: single Anthropic API call, no tools."""

from __future__ import annotations

import re

import anthropic

from agents.base_agent import AgentResponse, BaseAgent

_SYSTEM = (
    "You are a board-certified physician answering clinical questions from memory. "
    "Do NOT search the internet or reference external sources. "
    "For MCQ questions, state your answer as a single capital letter (A, B, C, D, or E) "
    "on the first line, followed by your reasoning."
)

_UNCERTAINTY_SIGNALS = re.compile(
    r"\b(limited evidence|evolving|insufficient evidence|uncertain|unclear|"
    r"debated|controversial|conflicting|emerging)\b",
    re.I,
)


class StaticAgent(BaseAgent):
    """Control condition: 0-shot, no tools, pure memorized knowledge."""

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        super().__init__(model)
        self._client = anthropic.AsyncAnthropic()

    async def run(self, case: dict) -> AgentResponse:
        prompt = _build_prompt(case)
        try:
            message = await self._client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = message.content[0].text if message.content else ""
        except Exception as exc:
            return AgentResponse(
                case_id=case["case_id"],
                agent="static",
                model=self.model,
                response="",
                reasoning="",
                confidence=0.0,
                uncertainty_flagged=False,
                error=str(exc),
            )

        answer = self._parse_letter(raw) if not case.get("is_open_ended") else raw
        return AgentResponse(
            case_id=case["case_id"],
            agent="static",
            model=self.model,
            response=answer,
            reasoning=raw,
            confidence=1.0,  # static agent has no explicit confidence
            uncertainty_flagged=bool(_UNCERTAINTY_SIGNALS.search(raw)),
        )


def _build_prompt(case: dict) -> str:
    parts = [case["question"]]
    for opt in case.get("options") or []:
        parts.append(f"{opt['key']}. {opt['text']}")
    return "\n".join(parts)
