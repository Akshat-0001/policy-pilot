"""MCP server exposing the agent's tools, so any MCP client (Claude Desktop,
Claude Code, Cursor) can search the documents and query configuration data.

Run:  policy-pilot serve-mcp      (stdio transport)
"""

from __future__ import annotations

try:  # mcp 2.x renamed FastMCP to MCPServer; the decorator API is the same.
    from mcp.server.mcpserver import MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
    from mcp.server.fastmcp.exceptions import ToolError

from .guardrails import UnsafeSQLError
from .tools import Toolbox


def build_server(toolbox: Toolbox):
    mcp = _Server("policy-pilot")

    @mcp.tool()
    def search_docs(query: str, k: int = 5) -> list[dict]:
        """Search insurance implementation documents (product specs, rating rules,
        claims requirements, underwriting rules, decision log). Cite results by `id`."""
        return toolbox.search_docs(query, k=max(1, min(k, 20)))

    @mcp.tool()
    def get_product_config(product_code: str) -> dict:
        """Get the configured product, coverages, rating factors and open
        configuration items for a product code such as MPC01 or HCT01."""
        return toolbox.get_product_config(product_code)

    @mcp.tool()
    def run_config_query(sql: str) -> list[dict]:
        """Run ONE read-only SELECT against the configuration database (max 50 rows).
        Call describe_config_schema first to see the tables."""
        try:
            return toolbox.run_config_query(sql)
        except UnsafeSQLError as exc:
            # ToolError text is sent back to the client, so the model can fix its query.
            raise ToolError(f"Query rejected by guardrail: {exc}") from exc

    @mcp.tool()
    def describe_config_schema() -> str:
        """Return the CREATE TABLE statements for the configuration database."""
        return toolbox.describe_config_schema()

    return mcp
