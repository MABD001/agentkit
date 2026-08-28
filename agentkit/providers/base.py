"""Model contract for the agent loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(slots=True)
class Decision:
    """One model turn: either call a tool, or answer."""

    thought: str
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    answer: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def is_answer(self) -> bool:
        return self.tool is None


class AgentModel(Protocol):
    name: str

    async def decide(
        self,
        question: str,
        transcript: list[tuple[str, str]],
        tool_descriptions: str,
        tool_specifications: list[dict[str, Any]],
    ) -> Decision: ...
