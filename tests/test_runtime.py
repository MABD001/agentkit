"""Runtime behaviour: the loop, budgets, approval gates and the trace."""

import pytest

from agentkit.config import Settings
from agentkit.providers.base import Decision
from agentkit.runtime import AgentRuntime
from agentkit.trace import StepKind


def kinds(result):
    return [step.kind for step in result.steps]


# ------------------------------------------------------------------ basics
async def test_answers_a_policy_question_using_a_tool(runtime):
    result = await runtime.run("What is the credit limit on a new trade account?")

    assert result.completed
    assert StepKind.TOOL_CALL in kinds(result)
    assert "2,500" in result.answer


async def test_trace_records_every_decision(runtime):
    result = await runtime.run("What is the credit limit on a new trade account?")

    assert kinds(result)[0] is StepKind.THOUGHT
    assert kinds(result)[-1] is StepKind.ANSWER
    # Indices are assigned in order so a UI can render the trace directly.
    assert [step.index for step in result.steps] == list(range(len(result.steps)))


async def test_runs_are_deterministic(runtime):
    # Determinism is what makes agent behaviour testable at all.
    first = await runtime.run("What is the total of all orders?")
    second = await runtime.run("What is the total of all orders?")
    assert first.answer == second.answer
    assert kinds(first) == kinds(second)


async def test_arithmetic_is_delegated_to_the_calculator(runtime):
    result = await runtime.run("What is the total value of all orders?")
    called = [step.tool for step in result.steps if step.kind is StepKind.TOOL_CALL]
    assert "sql_query" in called
    assert "calculator" in called


# ---------------------------------------------------------- approval gate
async def test_side_effecting_tool_suspends_for_approval(runtime):
    result = await runtime.run("Please refund order ORD-1004 for the customer.")

    assert not result.completed
    assert result.awaiting_approval is not None
    assert result.awaiting_approval["tool"] == "issue_refund"
    # Nothing has run yet: the refund tool must not have executed.
    assert not any(
        step.kind is StepKind.TOOL_CALL and step.tool == "issue_refund" for step in result.steps
    )


async def test_approval_carries_the_arguments_for_review(runtime):
    result = await runtime.run("Please refund order ORD-1004 for the customer.")
    arguments = result.awaiting_approval["arguments"]

    # The human sees exactly what would run, before it runs.
    assert arguments["order_id"] == "ORD-1004"
    assert arguments["amount"] == pytest.approx(612.25)


async def test_approving_executes_the_side_effect(runtime, tools):
    pending = await runtime.run("Please refund order ORD-1004 for the customer.")
    result = await runtime.resume(pending.run_id, approved=True)

    assert result.completed
    assert StepKind.APPROVAL_DECISION in kinds(result)
    assert tools.get("issue_refund").issued
    assert tools.get("issue_refund").issued[0].order_id == "ORD-1004"


async def test_denying_prevents_the_side_effect_and_the_agent_continues(runtime, tools):
    pending = await runtime.run("Please refund order ORD-1004 for the customer.")
    result = await runtime.resume(pending.run_id, approved=False, note="Needs manager review")

    # The money never moved.
    assert tools.get("issue_refund").issued == []
    # And the denial reached the agent as an observation rather than a crash.
    denial = next(s for s in result.steps if s.kind is StepKind.APPROVAL_DECISION)
    assert not denial.ok
    assert "Needs manager review" in denial.content
    assert any(
        s.kind is StepKind.OBSERVATION and "denied" in s.content.lower() for s in result.steps
    )


async def test_resuming_an_unknown_run_is_an_error(runtime):
    with pytest.raises(KeyError):
        await runtime.resume("does-not-exist", approved=True)


async def test_a_run_cannot_be_approved_twice(runtime):
    pending = await runtime.run("Please refund order ORD-1004 for the customer.")
    await runtime.resume(pending.run_id, approved=True)
    with pytest.raises(KeyError):
        await runtime.resume(pending.run_id, approved=True)


# ---------------------------------------------------------------- budgets
class LoopingModel:
    """A model that never stops calling a tool — the failure budgets exist for."""

    name = "looping"

    async def decide(self, question, transcript, tool_descriptions, tool_specifications):
        return Decision(
            thought="Checking again.",
            tool="file_search",
            arguments={"pattern": "policy"},
            prompt_tokens=10,
            completion_tokens=5,
        )


async def test_step_budget_stops_a_looping_agent(tools):
    runtime = AgentRuntime(
        model=LoopingModel(),
        tools=tools,
        settings=Settings(provider="scripted", max_steps=3, max_tokens=10_000, max_seconds=30),
    )
    result = await runtime.run("Loop forever please")

    assert not result.completed
    assert "step budget" in result.stopped_reason
    calls = [s for s in result.steps if s.kind is StepKind.TOOL_CALL]
    assert len(calls) == 3


async def test_token_budget_stops_a_looping_agent(tools):
    runtime = AgentRuntime(
        model=LoopingModel(),
        tools=tools,
        settings=Settings(provider="scripted", max_steps=100, max_tokens=40, max_seconds=30),
    )
    result = await runtime.run("Loop forever please")

    assert not result.completed
    assert "token budget" in result.stopped_reason


async def test_budget_stop_is_recorded_in_the_trace(tools):
    runtime = AgentRuntime(
        model=LoopingModel(),
        tools=tools,
        settings=Settings(provider="scripted", max_steps=2, max_tokens=10_000, max_seconds=30),
    )
    result = await runtime.run("Loop forever please")
    budget_steps = [s for s in result.steps if s.kind is StepKind.BUDGET]
    assert budget_steps and not budget_steps[0].ok


# ------------------------------------------------------- error resilience
class UnknownToolModel:
    name = "unknown-tool"

    def __init__(self):
        self.calls = 0

    async def decide(self, question, transcript, tool_descriptions, tool_specifications):
        self.calls += 1
        if self.calls == 1:
            return Decision(thought="Trying a tool.", tool="does_not_exist", arguments={})
        return Decision(thought="Recovered.", answer="Done after correcting course.")


async def test_an_unknown_tool_is_recoverable(tools, settings):
    runtime = AgentRuntime(model=UnknownToolModel(), tools=tools, settings=settings)
    result = await runtime.run("Do something")

    assert result.completed
    error = next(s for s in result.steps if s.kind is StepKind.ERROR)
    # The agent is told what it could have called instead.
    assert "file_search" in error.content
