"""High-level entry point: build dependencies, run a question, handle human review."""

from __future__ import annotations

import uuid
from typing import Callable

from .config_db import ConfigDB, build_db
from .ingest import chunk_corpus
from .llm import LLM, get_llm
from .nodes import Deps
from .retrieval import HybridIndex, get_embedder
from .settings import Settings
from .tools import Toolbox
from .tracing import RunTracer

Reviewer = Callable[[dict], dict]


def ingest(settings: Settings) -> dict:
    chunks = chunk_corpus(settings.docs_dir)
    index = HybridIndex.build(chunks, get_embedder(settings.embeddings))
    index.save(settings.index_dir)
    build_db(settings.db_path, settings.seed_sql)
    return {"chunks": len(chunks), "documents": len({c.doc for c in chunks}),
            "index_dir": str(settings.index_dir), "db": str(settings.db_path)}


def build_deps(settings: Settings, llm: LLM | None = None) -> Deps:
    index = HybridIndex.load(settings.index_dir, get_embedder(settings.embeddings))
    toolbox = Toolbox(index=index, db=ConfigDB(settings.db_path))
    return Deps(
        llm=llm or get_llm(settings.llm_provider, settings.model),
        toolbox=toolbox,
        tracer=RunTracer(settings.runs_dir),
        top_k=settings.top_k,
        max_attempts=settings.max_attempts,
        min_support=settings.min_support,
        retry_initial_interval=settings.retry_initial_interval,
    )


def reject_all(_payload: dict) -> dict:
    """Default reviewer for unattended runs: anything that failed the checks is escalated."""
    return {"action": "reject", "reviewer": "auto"}


class Agent:
    def __init__(self, deps: Deps):
        from .graph import build_graph

        self.deps = deps
        self.graph = build_graph(deps)

    def ask(self, question: str, reviewer: Reviewer = reject_all) -> dict:
        self.deps.tracer.start_run(question)
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        self.graph.invoke({"question": question}, config)
        while True:
            snapshot = self.graph.get_state(config)
            if not snapshot.next:  # graph finished
                result = dict(snapshot.values)
                self.deps.tracer.emit({"event": "run_end", "status": result.get("status")})
                return result
            from langgraph.types import Command

            payload = next(i.value for t in snapshot.tasks for i in t.interrupts)
            self.graph.invoke(Command(resume=reviewer(payload)), config)
