"""Composition root: builds the tool registry and the runtime."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from agentkit.config import Settings
from agentkit.providers.base import AgentModel
from agentkit.runtime import AgentRuntime
from agentkit.tools.base import ToolRegistry
from agentkit.tools.builtin import (
    CalculatorTool,
    FileSearchTool,
    HttpGetTool,
    IssueRefundTool,
    SqlQueryTool,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
DATABASE_PATH = DATA_DIR / "sales.db"

SEED_SQL = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, tier TEXT NOT NULL);
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    customer TEXT NOT NULL,
    placed_on TEXT NOT NULL,
    status TEXT NOT NULL,
    total REAL NOT NULL
);

INSERT INTO customers (id, name, tier) VALUES
    (1, 'Harlow Joinery', 'trade'),
    (2, 'Bevan Electrical', 'trade'),
    (3, 'Cora Whitfield', 'retail');

INSERT INTO orders (order_id, customer, placed_on, status, total) VALUES
    ('ORD-1001', 'Harlow Joinery',    '2026-07-02', 'delivered', 1240.50),
    ('ORD-1002', 'Bevan Electrical',  '2026-07-09', 'delivered',  380.00),
    ('ORD-1003', 'Cora Whitfield',    '2026-07-15', 'delivered',   94.99),
    ('ORD-1004', 'Harlow Joinery',    '2026-08-01', 'disputed',   612.25),
    ('ORD-1005', 'Bevan Electrical',  '2026-08-11', 'shipped',    1875.00);
"""


def ensure_seed_data() -> None:
    """Create the sample database and knowledge files if they are absent."""
    DATA_DIR.mkdir(exist_ok=True)
    KNOWLEDGE_DIR.mkdir(exist_ok=True)

    if not DATABASE_PATH.exists():
        connection = sqlite3.connect(DATABASE_PATH)
        try:
            connection.executescript(SEED_SQL)
            connection.commit()
        finally:
            connection.close()


def build_tools() -> ToolRegistry:
    ensure_seed_data()
    return ToolRegistry(
        [
            SqlQueryTool(DATABASE_PATH),
            CalculatorTool(),
            FileSearchTool(KNOWLEDGE_DIR),
            HttpGetTool(allowed_hosts={"api.github.com", "example.com"}),
            IssueRefundTool(),
        ]
    )


def build_model(settings: Settings) -> AgentModel:
    if settings.provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Either provide it, or leave PROVIDER=scripted "
                "to run the full agent loop offline."
            )
        from agentkit.providers.openai import OpenAiAgentModel

        return OpenAiAgentModel(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            temperature=settings.temperature,
            timeout=settings.request_timeout_seconds,
        )

    from agentkit.providers.scripted import ScriptedModel

    return ScriptedModel()


def build_runtime(settings: Settings) -> AgentRuntime:
    return AgentRuntime(model=build_model(settings), tools=build_tools(), settings=settings)
