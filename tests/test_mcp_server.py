import asyncio

from policy_pilot.mcp_server import build_server


def test_mcp_server_exposes_tools(deps):
    server = build_server(deps.toolbox)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"search_docs", "get_product_config", "run_config_query", "describe_config_schema"}


def test_mcp_tool_call_returns_results(deps):
    server = build_server(deps.toolbox)
    result = asyncio.run(server.call_tool("search_docs", {"query": "fast-track motor claims", "k": 2}))
    assert "claims_fnol" in str(result)


def test_mcp_sql_tool_rejects_writes(deps):
    server = build_server(deps.toolbox)
    try:
        result = str(asyncio.run(server.call_tool("run_config_query", {"sql": "DROP TABLE products"})))
    except Exception as exc:  # depending on the SDK version the ToolError is raised or returned
        result = str(exc)
    assert "rejected by guardrail" in result
