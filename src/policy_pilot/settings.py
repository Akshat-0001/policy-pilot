"""Settings read from environment variables (and a .env file if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    docs_dir: Path
    index_dir: Path
    db_path: Path
    seed_sql: Path
    runs_dir: Path | None
    llm_provider: str  # auto | anthropic | openai | offline
    model: str | None
    embeddings: str  # hashing | openai
    top_k: int
    max_attempts: int
    min_support: float
    retry_initial_interval: float


def load_settings(**overrides) -> Settings:
    load_dotenv()
    env = os.getenv
    runs = env("PP_RUNS_DIR", str(ROOT / "runs"))
    values = dict(
        docs_dir=Path(env("PP_DOCS_DIR", str(ROOT / "data" / "docs"))),
        index_dir=Path(env("PP_INDEX_DIR", str(ROOT / ".index"))),
        db_path=Path(env("PP_DB_PATH", str(ROOT / ".index" / "config.db"))),
        seed_sql=Path(env("PP_SEED_SQL", str(ROOT / "data" / "config_seed.sql"))),
        runs_dir=Path(runs) if runs else None,
        llm_provider=env("PP_LLM_PROVIDER", "auto"),
        model=env("PP_MODEL") or None,
        embeddings=env("PP_EMBEDDINGS", "hashing"),
        top_k=int(env("PP_TOP_K", "5")),
        max_attempts=int(env("PP_MAX_ATTEMPTS", "2")),
        min_support=float(env("PP_MIN_SUPPORT", "0.6")),
        retry_initial_interval=float(env("PP_RETRY_INTERVAL", "1.0")),
    )
    values.update({k: v for k, v in overrides.items() if v is not None})
    return Settings(**values)
