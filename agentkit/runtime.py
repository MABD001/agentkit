"""The agent loop.

    question
      -> model decides: call a tool, or answer
      -> if the tool has side effects: PAUSE for human approval
      -> execute, validate, observe
      -> repeat until an answer, or a budget is exhausted

Three things here are the difference between a demo and something operable:

**Budgets are enforced by the runtime, not requested of the model.** Steps,
tokens and wall-clock are all capped. A model that loops calling the same tool
cannot run up a bill, because the loop stops it.

**Side effects pause for a human.** When the model chooses a tool marked
``requires_approval``, the run halts and returns with ``awaiting_approval``
populated. Nothing has happened yet. A separate call resumes it with a decision.
Suspend/resume rather than a callback means an approval can take a day, survive
a process restart, and be recorded — a blocking prompt cannot.

**Everything is traced.** Every thought, call, observation, denial and budget
stop is a typed step, so a run can be rendered, replayed and asserted on.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import structlog

from agentkit.config import Settings
from agentkit.providers.base import AgentModel
from agentkit.tools.base import ToolRegistry
from agentkit.trace import RunResult, Step, StepKind

logger = structlog.get_logger(__name__)


class BudgetExceeded(Exception):
    """Raised internally when a run hits a limit; surfaced as a trace step."""


class AgentRuntime:
    def __init__(self, *, model: AgentModel, tools: ToolRegistry, settings: Settings) -> None:
        self.model = model
        self.tools = tools
        self.settings = settings
        #: Suspended runs, keyed by run id, waiting on a human decision.
        self._pending: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    async def run(self, question: str) -> RunResult:
        return await self._loop(
            run_id=uuid.uuid4().hex[:12],
            question=question,
            transcript=[],
            steps=[],
            tokens=0,
            started=time.perf_counter(),
        )

    async def resume(self, run_id: str, approved: bool, note: str = "") -> RunResult:
        """Resume a suspended run with a human decision."""
        state = self._pending.pop(run_id, None)
        if state is None:
            raise KeyError(f"No run awaiting approval with id {run_id!r}")

        steps: list[Step] = state["steps"]
        transcript: list[tuple[str, str]] = state["transcript"]
        tool_name: str = state["tool"]
        arguments: dict[str, Any] = state["arguments"]

        self._add(
            steps,
            Step(
                kind=StepKind.APPROVAL_DECISION,
                content=("Approved" + (f": {note}" if note else ""))
                if approved
                else ("Denied" + (f": {note}" if note else "")),
                tool=tool_name,
                ok=approved,
            ),
        )

        if not approved:
            # A denial is information the agent can act on, not a crash.
            observation = (
                f"The operator denied permission to run {tool_name}."
                + (f" Reason: {note}" if note else "")
            )
            transcript.append(("observation", observation))
            self._add(steps, Step(kind=StepKind.OBSERVATION, content=observation, ok=False))
        else:
            tool = self.tools.get(tool_name)
            if tool is None:
                raise KeyError(f"Unknown tool {tool_name!r}")
            await self._execute(tool_name, arguments, steps, transcript)

        return await self._loop(
            run_id=run_id,
            question=state["question"],
            transcript=transcript,
            steps=steps,
            tokens=state["tokens"],
            started=time.perf_counter() - state["elapsed"] / 1000,
        )

    # ------------------------------------------------------------------
    async def _loop(
        self,
        *,
        run_id: str,
        question: str,
        transcript: list[tuple[str, str]],
        steps: list[Step],
        tokens: int,
        started: float,
    ) -> RunResult:
        stopped_reason: str | None = None
        answer: str | None = None

        # Steps already taken count against the budget, so resuming a run
        # cannot be used to reset it.
        while True:
            taken = sum(1 for step in steps if step.kind is StepKind.TOOL_CALL)
            elapsed = time.perf_counter() - started

            if taken >= self.settings.max_steps:
                stopped_reason = f"step budget exhausted after {taken} tool calls"
            elif tokens >= self.settings.max_tokens:
                stopped_reason = f"token budget exhausted at {tokens} tokens"
            elif elapsed >= self.settings.max_seconds:
                stopped_reason = f"time budget exhausted after {elapsed:.1f}s"

            if stopped_reason:
                self._add(steps, Step(kind=StepKind.BUDGET, content=stopped_reason, ok=False))
                logger.info("agent.budget_exceeded", run_id=run_id, reason=stopped_reason)
                break

            decision = await self.model.decide(
                question=question,
                transcript=transcript,
                tool_descriptions=self.tools.describe(),
                tool_specifications=self.tools.specifications(),
            )
            tokens += decision.prompt_tokens + decision.completion_tokens

            self._add(steps, Step(kind=StepKind.THOUGHT, content=decision.thought))
            transcript.append(("thought", decision.thought))

            if decision.is_answer:
                answer = decision.answer or ""
                self._add(steps, Step(kind=StepKind.ANSWER, content=answer))
                break

            tool = self.tools.get(decision.tool or "")
            if tool is None:
                # An unknown tool is a recoverable mistake: tell the agent what
                # exists and let it try again on the next step.
                observation = (
                    f"No tool named {decision.tool!r}. Available: {', '.join(self.tools.names())}."
                )
                self._add(
                    steps,
                    Step(kind=StepKind.ERROR, content=observation, tool=decision.tool, ok=False),
                )
                transcript.append(("observation", observation))
                continue

            if tool.requires_approval:
                self._add(
                    steps,
                    Step(
                        kind=StepKind.APPROVAL_REQUEST,
                        content=f"{tool.name} has side effects and needs approval before running.",
                        tool=tool.name,
                        arguments=decision.arguments,
                    ),
                )
                self._pending[run_id] = {
                    "question": question,
                    "transcript": transcript,
                    "steps": steps,
                    "tokens": tokens,
                    "tool": tool.name,
                    "arguments": decision.arguments,
                    "elapsed": (time.perf_counter() - started) * 1000,
                }
                logger.info("agent.awaiting_approval", run_id=run_id, tool=tool.name)
                return RunResult(
                    run_id=run_id,
                    question=question,
                    answer=None,
                    steps=steps,
                    completed=False,
                    stopped_reason=None,
                    awaiting_approval={
                        "tool": tool.name,
                        "arguments": decision.arguments,
                        "description": tool.description,
                    },
                    tokens_used=tokens,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                )

            await self._execute(tool.name, decision.arguments, steps, transcript)

        return RunResult(
            run_id=run_id,
            question=question,
            answer=answer,
            steps=steps,
            completed=answer is not None,
            stopped_reason=stopped_reason,
            awaiting_approval=None,
            tokens_used=tokens,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )

    # ------------------------------------------------------------------
    async def _execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        steps: list[Step],
        transcript: list[tuple[str, str]],
    ) -> None:
        tool = self.tools.get(tool_name)
        if tool is None:
            raise KeyError(tool_name)

        self._add(
            steps,
            Step(kind=StepKind.TOOL_CALL, content=tool_name, tool=tool_name, arguments=arguments),
        )
        transcript.append(("tool", tool_name))

        started = time.perf_counter()
        result = await tool.invoke(arguments)

        # Retry transient failures a bounded number of times. Bounded, because
        # an unbounded retry on a deterministic error is just a slower failure.
        attempts = 0
        while not result.ok and attempts < self.settings.max_tool_retries:
            attempts += 1
            result = await tool.invoke(arguments)

        elapsed = (time.perf_counter() - started) * 1000
        observation = result.as_observation()

        self._add(
            steps,
            Step(
                kind=StepKind.OBSERVATION,
                content=observation,
                tool=tool_name,
                ok=result.ok,
                elapsed_ms=round(elapsed, 2),
            ),
        )
        transcript.append(("observation", observation))
        logger.info("agent.tool_executed", tool=tool_name, ok=result.ok, elapsed_ms=elapsed)

    @staticmethod
    def _add(steps: list[Step], step: Step) -> None:
        step.index = len(steps)
        steps.append(step)
