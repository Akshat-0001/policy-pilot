"""Lightweight tracing: one JSON line per node execution.

Every node is wrapped so we record its name, duration, status and a short note.
Events go to the run's state (so the CLI can print them) and to runs/<run_id>.jsonl.
If LANGSMITH_TRACING=true is set, LangGraph also sends full traces to LangSmith.
"""

from __future__ import annotations

import functools
import json
import logging
import time
import uuid
from pathlib import Path

log = logging.getLogger("policy_pilot")


class RunTracer:
    def __init__(self, runs_dir: Path | None = None):
        self.runs_dir = Path(runs_dir) if runs_dir else None
        self.run_id = "no-run"

    def start_run(self, question: str) -> str:
        self.run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.emit({"event": "run_start", "question": question})
        return self.run_id

    def emit(self, event: dict) -> dict:
        event = {"run_id": self.run_id, "ts": round(time.time(), 3), **event}
        log.debug(json.dumps(event, default=str))
        if self.runs_dir:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            with open(self.runs_dir / f"{self.run_id}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(event, default=str) + "\n")
        return event

    def wrap(self, name: str, fn):
        """Wrap a graph node. Nodes may return a private `_note` that ends up in the trace."""

        @functools.wraps(fn)
        def node(state):
            start = time.perf_counter()
            try:
                update = dict(fn(state) or {})
            except Exception as exc:
                # LangGraph's interrupt() works by raising; that is not a failure.
                status = "interrupted" if "Interrupt" in type(exc).__name__ else "error"
                self.emit({"event": "node", "node": name, "status": status,
                           "ms": _ms(start), "error": None if status == "interrupted" else repr(exc)})
                raise
            note = update.pop("_note", None)
            event = self.emit({"event": "node", "node": name, "status": "ok", "ms": _ms(start), "note": note})
            update["trace"] = [{k: event[k] for k in ("node", "status", "ms", "note")}]
            return update

        return node


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
