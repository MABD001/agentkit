"""Tool contract.

A tool declares a typed argument schema, whether it has side effects, and how
to run. Two properties make the difference between a demo and something you
would let near production data:

* ``requires_approval`` — the runtime pauses before executing it and asks a
  human. Anything that writes, sends, deletes or spends money sets this.
* ``schema`` — arguments are validated by Pydantic before the tool runs, so a
  malformed model output is a caught, replayable error rather than a traceback
  from inside the tool.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError


@dataclass(slots=True)
class ToolResult:
    ok: bool
    content: str
    data: dict[str, Any] | None = None

    def as_observation(self) -> str:
        prefix = "" if self.ok else "ERROR: "
        return f"{prefix}{self.content}"


class Tool(ABC):
    name: str
    description: str
    schema: type[BaseModel]
    #: Side-effecting tools stop the loop for human approval before running.
    requires_approval: bool = False

    @abstractmethod
    async def run(self, arguments: BaseModel) -> ToolResult: ...

    def validate(self, raw: dict[str, Any]) -> BaseModel:
        return self.schema.model_validate(raw)

    async def invoke(self, raw: dict[str, Any]) -> ToolResult:
        """Validate then run, turning bad arguments into a usable observation.

        Returning the validation error as an observation rather than raising
        lets the agent correct itself on the next step, which is usually what
        happens — models get an argument name wrong far more often than they
        pick the wrong tool.
        """
        try:
            arguments = self.validate(raw)
        except ValidationError as error:
            return ToolResult(
                ok=False,
                content=f"Invalid arguments for {self.name}: {error.errors(include_url=False)}",
            )
        return await self.run(arguments)

    def specification(self) -> dict[str, Any]:
        """OpenAI-style function schema, derived from the Pydantic model."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema.model_json_schema(),
            },
        }


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name {tool.name!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specifications(self) -> list[dict[str, Any]]:
        return [self._tools[name].specification() for name in self.names()]

    def describe(self) -> str:
        return "\n".join(
            f"- {name}({', '.join(self._tools[name].schema.model_fields)})"
            f"{' [needs approval]' if self._tools[name].requires_approval else ''}"
            f": {self._tools[name].description}"
            for name in self.names()
        )

    def __len__(self) -> int:
        return len(self._tools)
