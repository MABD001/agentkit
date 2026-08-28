"""Runtime configuration."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # "scripted" runs the whole agent loop with no API key and no network.
    provider: Literal["scripted", "openai"] = "scripted"

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    # --- Budgets ---------------------------------------------------------
    # An agent without limits is a way to spend money and wall-clock time in a
    # loop. These are enforced by the runtime, not suggested to the model.
    max_steps: int = 8
    max_tokens: int = 20_000
    max_seconds: float = 60.0
    max_tool_retries: int = 2

    temperature: float = 0.0
    request_timeout_seconds: float = 60.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
