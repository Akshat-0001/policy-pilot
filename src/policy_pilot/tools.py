"""The tools the agent can use. The same Toolbox backs the in-graph agent and the
MCP server, so Claude Desktop / Claude Code see exactly what the agent sees."""

from __future__ import annotations

from dataclasses import dataclass

from .config_db import ConfigDB
from .retrieval import HybridIndex


@dataclass
class Toolbox:
    index: HybridIndex
    db: ConfigDB

    def search_docs(self, query: str, k: int = 5) -> list[dict]:
        """Hybrid search over the implementation documents. Each result has an `id`
        to cite, the document title, section, text and ranking details."""
        return [h.to_dict() for h in self.index.search(query, k=k)]

    def get_product_config(self, product_code: str) -> dict:
        """Product record, coverages, rating factors and configuration work items."""
        return self.db.product_config(product_code)

    def run_config_query(self, sql: str) -> list[dict]:
        """Run one read-only SELECT against the configuration database."""
        return self.db.query(sql)

    def describe_config_schema(self) -> str:
        return self.db.schema()

    def known_product_codes(self) -> list[str]:
        return self.db.product_codes()


CONFIG_TABLES = ("products", "coverages", "rating_factors", "config_items")


def config_to_chunks(config: dict) -> list[dict]:
    """Turn a product config lookup into context entries the model can cite,
    one per table, e.g. [cfg_config_items_hct01:0]."""
    code = config.get("product_code", "unknown")
    if not config.get("found"):
        return [{
            "id": f"cfg_products_{code.lower()}:0",
            "doc": "config_db",
            "title": "Configuration database",
            "source": "Configuration database",
            "section": "products",
            "text": f"No product with code {code} exists in the configuration database.",
            "score": 0.0,
        }]
    chunks = []
    for table in CONFIG_TABLES:
        rows = config.get(table) or []
        if not rows:
            continue
        lines = ["; ".join(f"{k}={v}" for k, v in row.items() if v is not None) for row in rows]
        chunks.append({
            "id": f"cfg_{table}_{code.lower()}:0",
            "doc": "config_db",
            "title": "Configuration database",
            "source": "Configuration database",
            "section": table,
            "text": f"Table {table} for product {code}:\n" + "\n".join(f"- {line}" for line in lines),
            "score": 0.0,
        })
    return chunks
