"""OpenAI-compatible agent model using native tool calling."""

from __future__ import annotations

import json
from typing import Any

import httpx

from agentkit.providers.base import Decision

SYSTEM_PROMPT = """\
You are a careful assistant that answers by using tools.

Rules:
1. Prefer a tool over your own knowledge for anything factual or numeric.
2. Use the calculator for arithmetic — do not compute in your head.
3. Take one step at a time and read each observation before deciding the next.
4. When you have enough information, answer directly and stop calling tools.
5. If a tool reports an error, read it and correct your arguments.

Available tools:
{tools}
"""


class OpenAiAgentModel:
    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout: float = 60.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._timeout = timeout

    async def decide(
        self,
        question: str,
        transcript: list[tuple[str, str]],
        tool_descriptions: str,
        tool_specifications: list[dict[str, Any]],
    ) -> Decision:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT.format(tools=tool_descriptions)},
            {"role": "user", "content": question},
        ]
        for role, content in transcript:
            # Tool results are fed back as user-visible observations rather than
            # as `tool` messages, so a run stays replayable even after the
            # approval gate has interrupted and resumed it.
            messages.append(
                {"role": "assistant" if role in {"thought", "tool"} else "user", "content": content}
            )

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self._model,
                    "temperature": self._temperature,
                    "messages": messages,
                    "tools": tool_specifications,
                    "tool_choice": "auto",
                },
            )
            response.raise_for_status()
            payload = response.json()

        choice = payload["choices"][0]["message"]
        usage = payload.get("usage", {})
        calls = choice.get("tool_calls") or []

        if calls:
            call = calls[0]["function"]
            try:
                arguments = json.loads(call["arguments"] or "{}")
            except json.JSONDecodeError:
                # Malformed arguments become a validated tool error downstream,
                # which the agent can see and correct.
                arguments = {"__raw": call["arguments"]}
            return Decision(
                thought=choice.get("content") or f"Calling {call['name']}.",
                tool=call["name"],
                arguments=arguments,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
            )

        return Decision(
            thought="Answering from the information gathered.",
            answer=choice.get("content") or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )
