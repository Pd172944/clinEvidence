"""Abstract base class that all agents must implement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentResponse:
    case_id: str
    agent: str
    model: str
    response: str                       # Predicted answer letter or free text
    reasoning: str
    confidence: float                   # 0–1
    uncertainty_flagged: bool
    conflicts_detected: list[str] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: int = 0
    loop_iterations: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        import dataclasses
        return dataclasses.asdict(self)


class BaseAgent(ABC):
    """All agents share this interface.  Adding a new model or strategy only
    requires creating a new subclass in the agents/ directory."""

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    async def run(self, case: dict) -> AgentResponse:
        """Run the agent on a single case and return a structured response."""
        ...

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_letter(text: str) -> str:
        """Extract the first answer letter (A–E) from a model response."""
        import re
        m = re.search(r"\b([A-E])\b", text.upper())
        return m.group(1) if m else text.strip()[:1].upper()
