import pytest

from agentkit.config import Settings
from agentkit.factory import build_tools
from agentkit.providers.scripted import ScriptedModel
from agentkit.runtime import AgentRuntime


@pytest.fixture
def settings() -> Settings:
    return Settings(provider="scripted", max_steps=6, max_tokens=50_000, max_seconds=30)


@pytest.fixture
def tools():
    return build_tools()


@pytest.fixture
def runtime(settings, tools) -> AgentRuntime:
    return AgentRuntime(model=ScriptedModel(), tools=tools, settings=settings)
