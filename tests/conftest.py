from pathlib import Path

import pytest

from policy_pilot.agent import build_deps, ingest
from policy_pilot.settings import load_settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pp")
    s = load_settings(
        docs_dir=ROOT / "data" / "docs",
        seed_sql=ROOT / "data" / "config_seed.sql",
        index_dir=tmp / "index",
        db_path=tmp / "index" / "config.db",
        runs_dir=tmp / "runs",
        llm_provider="offline",
        embeddings="hashing",
        retry_initial_interval=0.01,
    )
    ingest(s)
    return s


@pytest.fixture()
def deps(settings):
    return build_deps(settings)


class ScriptedLLM:
    """Returns canned replies by prompt role, in order. Lets tests force any path."""

    name = "scripted"

    def __init__(self, **by_role):
        self.by_role = {role: list(replies) for role, replies in by_role.items()}
        self.calls = []

    def complete(self, system: str, user: str) -> str:
        role = system.splitlines()[0].removeprefix("ROLE: ").replace("-", "_")
        self.calls.append(role)
        replies = self.by_role[role]
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply
