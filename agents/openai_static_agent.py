"""Static agent backed by OpenAI (GPT-4o, etc.)."""

from __future__ import annotations

import re

from openai import AsyncOpenAI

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


class OpenAIStaticAgent(BaseAgent):
    """0-shot OpenAI model — same interface as StaticAgent."""

    def __init__(self, model: str = "gpt-4o") -> None:
        super().__init__(model)
        self._client = AsyncOpenAI()

    async def run(self, case: dict) -> AgentResponse:
        prompt = _build_prompt(case)
        try:
            completion = await self._client.chat.completions.create(
                model=self.model,
                max_tokens=1024,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            )
            raw = completion.choices[0].message.content or ""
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
            confidence=1.0,
            uncertainty_flagged=bool(_UNCERTAINTY_SIGNALS.search(raw)),
        )


def _build_prompt(case: dict) -> str:
    parts = [case["question"]]
    for opt in case.get("options") or []:
        parts.append(f"{opt['key']}. {opt['text']}")
    return "\n".join(parts)
