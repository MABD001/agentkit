"""The bundled tools.

Chosen to cover the four shapes that matter: read-only query, pure computation,
network egress, and a side effect that must be approved. Each one is small
enough to read in a minute and shows how the contract is meant to be used.
"""

from __future__ import annotations

import ast
import operator
import re
import sqlite3
from pathlib import Path
from typing import Any, ClassVar

import httpx
from pydantic import BaseModel, Field

from agentkit.tools.base import Tool, ToolResult


# --------------------------------------------------------------------------
class SqlArgs(BaseModel):
    query: str = Field(description="A single read-only SQL SELECT statement.")


class SqlQueryTool(Tool):
    """Read-only SQL against a bundled SQLite database.

    The safety here is deliberately layered rather than trusting one check:
    the connection is opened read-only via a URI, a statement allow-list
    rejects anything that is not a single SELECT, and results are truncated.
    Prompting a model not to write is not a security control.
    """

    name = "sql_query"
    description = "Run a read-only SELECT against the sales database (tables: orders, customers)."
    schema = SqlArgs
    requires_approval = False

    _FORBIDDEN: ClassVar[re.Pattern] = re.compile(
        r"\b(insert|update|delete|drop|alter|create|attach|pragma|vacuum|replace)\b", re.I
    )

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)

    async def run(self, arguments: SqlArgs) -> ToolResult:
        query = arguments.query.strip().rstrip(";")

        if not query.lower().startswith("select"):
            return ToolResult(False, "Only SELECT statements are permitted.")
        if ";" in query:
            return ToolResult(False, "Only a single statement is permitted.")
        if self._FORBIDDEN.search(query):
            return ToolResult(False, "Statement contains a forbidden keyword.")

        try:
            # Opened read-only at the driver level, so the allow-list above is
            # a second line of defence rather than the only one.
            connection = sqlite3.connect(f"file:{self.database_path}?mode=ro", uri=True)
            connection.row_factory = sqlite3.Row
            try:
                rows = connection.execute(query).fetchmany(50)
            finally:
                connection.close()
        except sqlite3.Error as error:
            return ToolResult(False, f"SQL error: {error}")

        if not rows:
            return ToolResult(True, "0 rows.", {"rows": []})

        records = [dict(row) for row in rows]
        header = " | ".join(records[0])
        body = "\n".join(" | ".join(str(value) for value in record.values()) for record in records)
        return ToolResult(True, f"{len(records)} row(s).\n{header}\n{body}", {"rows": records})


# --------------------------------------------------------------------------
class CalculatorArgs(BaseModel):
    expression: str = Field(description="An arithmetic expression, e.g. '(1200 * 0.12) + 40'.")


class CalculatorTool(Tool):
    """Arithmetic via an AST walk rather than eval().

    Language models are unreliable at arithmetic and completely reliable at
    producing a string, so the sane division of labour is to let the model
    write the expression and have something deterministic evaluate it. Using
    `eval` here would be a remote code execution hole with extra steps.
    """

    name = "calculator"
    description = "Evaluate an arithmetic expression exactly."
    schema = CalculatorArgs

    _OPERATORS: ClassVar[dict[type, Any]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _evaluate(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("Only numeric literals are allowed")
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in self._OPERATORS:
            left, right = self._evaluate(node.left), self._evaluate(node.right)
            if type(node.op) in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
                raise ValueError("Division by zero")
            # Bound exponents: 2**10**9 is a denial of service, not a sum.
            if isinstance(node.op, ast.Pow) and (abs(right) > 64 or abs(left) > 1e6):
                raise ValueError("Exponent out of supported range")
            return self._OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._OPERATORS:
            return self._OPERATORS[type(node.op)](self._evaluate(node.operand))
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    async def run(self, arguments: CalculatorArgs) -> ToolResult:
        try:
            tree = ast.parse(arguments.expression, mode="eval")
            value = self._evaluate(tree.body)
        except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError) as error:
            return ToolResult(False, f"Could not evaluate: {error}")
        rendered = f"{value:g}"
        return ToolResult(True, rendered, {"value": value})


# --------------------------------------------------------------------------
class FileSearchArgs(BaseModel):
    pattern: str = Field(description="Case-insensitive substring to search for.")


class FileSearchTool(Tool):
    """Substring search across a fixed document directory."""

    name = "file_search"
    description = "Search the knowledge directory for lines containing a phrase."
    schema = FileSearchArgs

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    async def run(self, arguments: FileSearchArgs) -> ToolResult:
        if not self.root.is_dir():
            return ToolResult(False, f"Knowledge directory {self.root} does not exist.")

        needle = arguments.pattern.lower()
        matches: list[str] = []
        for path in sorted(self.root.rglob("*.md")):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if needle in line.lower():
                    matches.append(f"{path.name}:{number}: {line.strip()}")
                if len(matches) >= 20:
                    break

        if not matches:
            return ToolResult(True, f"No matches for {arguments.pattern!r}.", {"matches": []})
        return ToolResult(True, "\n".join(matches), {"matches": matches})


# --------------------------------------------------------------------------
class HttpArgs(BaseModel):
    url: str = Field(description="An absolute https:// URL to fetch.")


class HttpGetTool(Tool):
    """Outbound HTTP GET, restricted to an explicit host allow-list.

    Network egress from an agent is the classic exfiltration path: convince the
    model to put data in a query string and call out. An allow-list set by the
    operator — not by the model — is the only reliable control.
    """

    name = "http_get"
    description = "Fetch a URL from the allowed hosts and return the first 800 characters."
    schema = HttpArgs

    def __init__(self, allowed_hosts: set[str]) -> None:
        self.allowed_hosts = allowed_hosts

    async def run(self, arguments: HttpArgs) -> ToolResult:
        from urllib.parse import urlparse

        parsed = urlparse(arguments.url)
        if parsed.scheme != "https":
            return ToolResult(False, "Only https:// URLs are permitted.")
        if parsed.hostname not in self.allowed_hosts:
            return ToolResult(
                False,
                f"Host {parsed.hostname!r} is not on the allow-list "
                f"({', '.join(sorted(self.allowed_hosts))}).",
            )

        try:
            async with httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
                response = await client.get(arguments.url)
                response.raise_for_status()
        except httpx.HTTPError as error:
            return ToolResult(False, f"Request failed: {error}")

        return ToolResult(True, response.text[:800], {"status": response.status_code})


# --------------------------------------------------------------------------
class RefundArgs(BaseModel):
    order_id: str = Field(description="The order to refund, e.g. 'ORD-1004'.")
    amount: float = Field(gt=0, description="Amount to refund, in pounds.")
    reason: str = Field(min_length=3, description="Why the refund is being issued.")


class IssueRefundTool(Tool):
    """A side effect. Never runs without explicit human approval.

    This is the whole point of the approval gate: the model can decide a refund
    is warranted and assemble the arguments, but a person confirms before money
    moves. The runtime enforces it — the tool is not reachable any other way.
    """

    name = "issue_refund"
    description = "Issue a refund against an order. Requires human approval before it runs."
    schema = RefundArgs
    requires_approval = True

    def __init__(self) -> None:
        self.issued: list[RefundArgs] = []

    async def run(self, arguments: RefundArgs) -> ToolResult:
        self.issued.append(arguments)
        return ToolResult(
            True,
            f"Refund of £{arguments.amount:.2f} issued against {arguments.order_id} "
            f"({arguments.reason}).",
            {"order_id": arguments.order_id, "amount": arguments.amount},
        )
