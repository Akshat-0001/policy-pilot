"""Read-only access to the product configuration database (SQLite)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .guardrails import guard_sql

MAX_ROWS = 50


def build_db(db_path: Path, seed_sql: Path) -> Path:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    with sqlite3.connect(db_path) as conn:
        conn.executescript(Path(seed_sql).read_text(encoding="utf-8"))
    return db_path


class ConfigDB:
    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Config DB not found at {self.path}. Run `policy-pilot ingest` first.")

    def _connect(self) -> sqlite3.Connection:
        # mode=ro: even a query that slipped past guard_sql cannot write.
        conn = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def _rows(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchmany(MAX_ROWS)]

    def query(self, sql: str) -> list[dict]:
        """Run an agent-written query after the SQL guard has approved it."""
        safe = guard_sql(sql)
        return self._rows(f"SELECT * FROM ({safe}) LIMIT {MAX_ROWS}")

    def product_codes(self) -> list[str]:
        return [r["code"] for r in self._rows("SELECT code FROM products ORDER BY code")]

    def product_config(self, code: str) -> dict:
        code = code.strip().upper()
        product = self._rows("SELECT * FROM products WHERE code = ?", (code,))
        if not product:
            return {"product_code": code, "found": False}
        return {
            "product_code": code,
            "found": True,
            "products": product,
            "coverages": self._rows("SELECT * FROM coverages WHERE product_code = ?", (code,)),
            "rating_factors": self._rows("SELECT * FROM rating_factors WHERE product_code = ?", (code,)),
            "config_items": self._rows("SELECT * FROM config_items WHERE product_code = ?", (code,)),
        }

    def schema(self) -> str:
        rows = self._rows("SELECT sql FROM sqlite_master WHERE type = 'table' ORDER BY name")
        return "\n\n".join(r["sql"] for r in rows)
