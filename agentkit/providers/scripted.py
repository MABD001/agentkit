"""Deterministic offline agent model.

This is what makes the runtime testable and the repository runnable without an
API key. It is a small rule-based planner, not a canned transcript: it reads
the question and the observations so far and decides what to do next, so the
loop, the budgets, the approval gate, retries and the trace are all genuinely
exercised.

Being deterministic is the point. Agent behaviour is notoriously hard to test
because the same prompt produces a different plan each run; here the same
question always produces the same trace, so a regression in the runtime shows
up as a failing assertion rather than a flaky one.
"""

from __future__ import annotations

import re
from typing import Any

from agentkit.providers.base import Decision

_ORDER_RE = re.compile(r"\bORD-\d+\b", re.I)
_MONEY_RE = re.compile(r"£\s*([0-9]+(?:\.[0-9]{1,2})?)")


class ScriptedModel:
    """Rule-based planner over the observation transcript."""

    name = "scripted"

    async def decide(
        self,
        question: str,
        transcript: list[tuple[str, str]],
        tool_descriptions: str,
        tool_specifications: list[dict[str, Any]],
    ) -> Decision:
        lowered = question.lower()
        observations = [content for role, content in transcript if role == "observation"]
        used = [content for role, content in transcript if role == "tool"]

        available = {spec["function"]["name"] for spec in tool_specifications}
        tokens = len(question.split()) + sum(len(o.split()) for o in observations)

        def decision(**kwargs: Any) -> Decision:
            return Decision(prompt_tokens=tokens, completion_tokens=12, **kwargs)

        # --- refund workflow: look the order up, then request approval ------
        if "refund" in lowered and "issue_refund" in available:
            order = _ORDER_RE.search(question)
            if order and "sql_query" not in used and "sql_query" in available:
                return decision(
                    thought=f"I need the order total for {order.group(0)} before refunding.",
                    tool="sql_query",
                    arguments={
                        "query": "SELECT order_id, customer, total FROM orders "
                        f"WHERE order_id = '{order.group(0).upper()}'"
                    },
                )
            if order and "issue_refund" not in used:
                amount = self._amount_from(observations) or 0.0
                if amount <= 0:
                    return decision(
                        thought="No order total was found, so I cannot propose a refund amount.",
                        answer=f"I could not find an order matching {order.group(0)}.",
                    )
                return decision(
                    thought=f"The order total is £{amount:.2f}. Refunding requires approval.",
                    tool="issue_refund",
                    arguments={
                        "order_id": order.group(0).upper(),
                        "amount": amount,
                        "reason": "Customer refund request",
                    },
                )
            if "issue_refund" in used:
                return decision(
                    thought="The refund has been processed.",
                    answer=observations[-1] if observations else "Refund processed.",
                )

        # --- aggregation: query, then compute exactly ------------------------
        if any(word in lowered for word in ("total", "sum", "average", "how much")) and (
            "sql_query" in available
        ):
            if "sql_query" not in used:
                return decision(
                    thought="This needs figures from the orders table.",
                    tool="sql_query",
                    arguments={"query": "SELECT order_id, customer, total FROM orders"},
                )
            if "calculator" not in used and "calculator" in available:
                totals = self._totals_from(observations)
                if totals:
                    return decision(
                        thought="Adding the order totals exactly rather than estimating them.",
                        tool="calculator",
                        arguments={"expression": " + ".join(f"{t:g}" for t in totals)},
                    )
            return decision(
                thought="I have the figures I need.",
                answer=self._summarise(observations),
            )

        # --- policy lookup ---------------------------------------------------
        if "file_search" in available and "file_search" not in used:
            keywords = [
                word
                for word in re.findall(r"[a-z]{4,}", lowered)
                if word not in {"what", "does", "policy", "about", "tell", "there", "which"}
            ]
            if keywords:
                return decision(
                    thought=f"Searching the knowledge base for '{keywords[0]}'.",
                    tool="file_search",
                    arguments={"pattern": keywords[0]},
                )

        return decision(
            thought="I have enough to answer.",
            answer=self._summarise(observations) if observations else
            "I do not have a tool that can answer that.",
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _totals_from(observations: list[str]) -> list[float]:
        for observation in observations:
            values: list[float] = []
            for line in observation.splitlines()[2:]:
                parts = [part.strip() for part in line.split("|")]
                if parts and parts[-1].replace(".", "", 1).isdigit():
                    values.append(float(parts[-1]))
            if values:
                return values
        return []

    @staticmethod
    def _amount_from(observations: list[str]) -> float | None:
        for observation in observations:
            money = _MONEY_RE.search(observation)
            if money:
                return float(money.group(1))
            totals = ScriptedModel._totals_from([observation])
            if totals:
                return totals[0]
        return None

    @staticmethod
    def _summarise(observations: list[str]) -> str:
        if not observations:
            return "No information was gathered."
        return observations[-1].strip()
