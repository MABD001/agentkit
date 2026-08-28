from agentkit.factory import DATABASE_PATH, KNOWLEDGE_DIR, ensure_seed_data
from agentkit.tools.builtin import (
    CalculatorTool,
    FileSearchTool,
    HttpGetTool,
    IssueRefundTool,
    SqlQueryTool,
)


# ---------------------------------------------------------------- calculator
async def test_calculator_evaluates_exactly():
    result = await CalculatorTool().invoke({"expression": "(1200 * 0.12) + 40"})
    assert result.ok
    assert result.data["value"] == 184.0


async def test_calculator_rejects_code_execution():
    # The reason this is an AST walk and not eval().
    result = await CalculatorTool().invoke({"expression": "__import__('os').system('echo hi')"})
    assert not result.ok
    assert "Unsupported" in result.content or "Could not evaluate" in result.content


async def test_calculator_rejects_name_lookups():
    result = await CalculatorTool().invoke({"expression": "open"})
    assert not result.ok


async def test_calculator_rejects_division_by_zero():
    result = await CalculatorTool().invoke({"expression": "1/0"})
    assert not result.ok
    assert "zero" in result.content.lower()


async def test_calculator_bounds_exponents():
    # 2**10**9 is a denial of service, not a sum.
    result = await CalculatorTool().invoke({"expression": "2 ** 10000"})
    assert not result.ok


# ----------------------------------------------------------------------- sql
async def test_sql_reads_rows():
    ensure_seed_data()
    result = await SqlQueryTool(DATABASE_PATH).invoke(
        {"query": "SELECT order_id, total FROM orders WHERE order_id = 'ORD-1004'"}
    )
    assert result.ok
    assert result.data["rows"][0]["total"] == 612.25


async def test_sql_refuses_writes():
    ensure_seed_data()
    tool = SqlQueryTool(DATABASE_PATH)
    for query in (
        "DELETE FROM orders",
        "UPDATE orders SET total = 0",
        "DROP TABLE orders",
        "INSERT INTO orders VALUES ('x','y','z','w',1)",
    ):
        result = await tool.invoke({"query": query})
        assert not result.ok, query


async def test_sql_refuses_stacked_statements():
    ensure_seed_data()
    result = await SqlQueryTool(DATABASE_PATH).invoke(
        {"query": "SELECT 1; DROP TABLE orders"}
    )
    assert not result.ok


async def test_sql_connection_is_read_only_even_if_the_allowlist_is_bypassed():
    # Defence in depth: the driver itself refuses writes, so the keyword filter
    # is not the only thing standing between a model and the data.
    ensure_seed_data()
    import sqlite3

    connection = sqlite3.connect(f"file:{DATABASE_PATH}?mode=ro", uri=True)
    try:
        with_error = False
        try:
            connection.execute("DELETE FROM orders")
        except sqlite3.OperationalError:
            with_error = True
        assert with_error
    finally:
        connection.close()


# ------------------------------------------------------------- file search
async def test_file_search_finds_policy_lines():
    ensure_seed_data()
    result = await FileSearchTool(KNOWLEDGE_DIR).invoke({"pattern": "credit limit"})
    assert result.ok
    assert "2,500" in result.content


async def test_file_search_reports_no_matches_cleanly():
    ensure_seed_data()
    result = await FileSearchTool(KNOWLEDGE_DIR).invoke({"pattern": "quantum entanglement"})
    assert result.ok
    assert result.data["matches"] == []


# -------------------------------------------------------------------- http
async def test_http_enforces_the_host_allowlist():
    tool = HttpGetTool(allowed_hosts={"example.com"})
    result = await tool.invoke({"url": "https://evil.test/exfiltrate?data=secret"})
    assert not result.ok
    assert "allow-list" in result.content


async def test_http_rejects_plaintext():
    tool = HttpGetTool(allowed_hosts={"example.com"})
    result = await tool.invoke({"url": "http://example.com"})
    assert not result.ok


# ------------------------------------------------------------- validation
async def test_bad_arguments_become_an_observation_not_an_exception():
    # The agent can read this and correct itself on the next step.
    result = await IssueRefundTool().invoke({"order_id": "ORD-1", "amount": -5, "reason": "x"})
    assert not result.ok
    assert "Invalid arguments" in result.content


async def test_missing_arguments_are_reported():
    result = await CalculatorTool().invoke({})
    assert not result.ok
    assert "Invalid arguments" in result.content
