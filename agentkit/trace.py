"""The execution trace.

An agent that produces only a final answer is impossible to debug and
impossible to trust. Every decision the runtime makes is recorded as a typed
step so it can be rendered, replayed and asserted on in tests.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class StepKind(StrEnum):
    THOUGHT = "thought"
    TOOL_CALL = "tool_call"
    OBSERVATION = "observation"
    APPROVAL_REQUEST = "approval_request"
    APPROVAL_DECISION = "approval_decision"
    ANSWER = "answer"
    ERROR = "error"
    BUDGET = "budget"


@dataclass(slots=True)
class Step:
    kind: StepKind
    content: str
    index: int = 0
    tool: str | None = None
    arguments: dict[str, Any] | None = None
    ok: bool = True
    elapsed_ms: float = 0.0
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["kind"] = self.kind.value
        return payload


@dataclass(slots=True)
class RunResult:
    run_id: str
    question: str
    answer: str | None
    steps: list[Step]
    completed: bool
    stopped_reason: str | None
    awaiting_approval: dict[str, Any] | None
    tokens_used: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "question": self.question,
            "answer": self.answer,
            "steps": [step.to_dict() for step in self.steps],
            "completed": self.completed,
            "stopped_reason": self.stopped_reason,
            "awaiting_approval": self.awaiting_approval,
            "tokens_used": self.tokens_used,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }
