"""Graph state and node functions.

Nodes are plain functions of state -> partial update, built by `make_nodes(deps)`,
so they can be unit-tested without running the graph.

Flow:
    plan -> [lookup_config] -> retrieve -> answer -> check
    check -- passed ------------------------------> finalize
    check -- failed, attempts left --> refine -> retrieve (loop)
    check -- failed, no attempts left -> human_review -> finalize
"""

from __future__ import annotations

import json
import operator
import re
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field, ValidationError

from . import prompts
from .guardrails import REFUSAL, check_grounding
from .llm import LLM
from .tools import Toolbox, config_to_chunks
from .tracing import RunTracer

MAX_DOC_CHUNKS = 10
REVIEW_STATUSES = {"approved_by_reviewer", "edited_by_reviewer", "escalated"}
_CODE = re.compile(r"\b[A-Z]{3}\d{2}\b")


class AgentState(TypedDict, total=False):
    question: str
    plan: dict
    queries: list[str]
    context: list[dict]
    draft: str
    grounding: dict
    attempts: int
    feedback: list[str]
    final_answer: str
    status: str  # answered | refused | approved_by_reviewer | edited_by_reviewer | escalated
    review: dict
    trace: Annotated[list[dict], operator.add]


class Plan(BaseModel):
    search_queries: list[str] = Field(min_length=1, max_length=4)
    needs_config: bool = False
    product_codes: list[str] = Field(default_factory=list)
    reasoning: str = ""


@dataclass
class Deps:
    llm: LLM
    toolbox: Toolbox
    tracer: RunTracer
    top_k: int = 5
    max_attempts: int = 2
    min_support: float = 0.6
    retry_initial_interval: float = 1.0


def parse_json_object(text: str) -> dict:
    """Pull the first JSON object out of a model reply (handles ```json fences and chatter)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    obj = json.loads(text[start: end + 1])
    if not isinstance(obj, dict):
        raise ValueError("JSON is not an object")
    return obj


def _dedupe(items):
    seen, out = set(), []
    for x in items:
        key = x.strip().lower() if isinstance(x, str) else x
        if key and key not in seen:
            seen.add(key)
            out.append(x.strip() if isinstance(x, str) else x)
    return out


def route_after_plan(state: AgentState) -> str:
    return "lookup_config" if state["plan"].get("needs_config") else "retrieve"


def make_route_after_check(max_attempts: int):
    def route_after_check(state: AgentState) -> str:
        if state["grounding"]["passed"]:
            return "finalize"
        if state.get("attempts", 0) < max_attempts:
            return "refine"
        return "human_review"

    return route_after_check


def make_nodes(deps: Deps) -> SimpleNamespace:
    llm, tools = deps.llm, deps.toolbox

    def plan(state: AgentState) -> dict:
        q = state["question"]
        raw = llm.complete(prompts.PLAN_SYSTEM, prompts.plan_user(q))
        note = "parsed"
        try:
            p = Plan.model_validate(parse_json_object(raw))
        except (ValueError, ValidationError) as first:
            repair = prompts.PLAN_REPAIR.format(error=str(first)[:200], raw=raw[:400])
            raw = llm.complete(prompts.PLAN_SYSTEM, prompts.plan_user(q) + repair)
            try:
                p = Plan.model_validate(parse_json_object(raw))
                note = "repaired"
            except (ValueError, ValidationError):
                codes = _CODE.findall(q)
                p = Plan(search_queries=[q], needs_config=bool(codes), product_codes=codes,
                         reasoning="fallback plan: model output was not valid JSON")
                note = "fallback"
        known = set(tools.known_product_codes())
        codes = _dedupe([c.upper() for c in p.product_codes + _CODE.findall(q)])
        plan_out = p.model_dump() | {"product_codes": [c for c in codes if c in known] or codes}
        return {
            "plan": plan_out,
            "queries": _dedupe([q] + p.search_queries)[:4],
            "attempts": 0,
            "feedback": [],
            "context": [],
            "_note": f"{note}; config={plan_out['needs_config']}; codes={plan_out['product_codes']}",
        }

    def lookup_config(state: AgentState) -> dict:
        codes = state["plan"].get("product_codes") or tools.known_product_codes()
        chunks = []
        for code in codes[:3]:
            chunks.extend(config_to_chunks(tools.get_product_config(code)))
        return {"context": chunks, "_note": f"{len(chunks)} config tables for {codes[:3]}"}

    def retrieve(state: AgentState) -> dict:
        k = deps.top_k + 2 * state.get("attempts", 0)  # widen the search on retries
        config_chunks = [c for c in state.get("context", []) if c["doc"] == "config_db"]
        best: dict[str, dict] = {}
        for query in state["queries"]:
            for hit in tools.search_docs(query, k=k):
                if hit["id"] not in best or hit["score"] > best[hit["id"]]["score"]:
                    best[hit["id"]] = hit
        docs = sorted(best.values(), key=lambda h: -h["score"])[:MAX_DOC_CHUNKS]
        return {"context": config_chunks + docs,
                "_note": f"{len(docs)} doc chunks, {len(config_chunks)} config chunks, k={k}"}

    def answer(state: AgentState) -> dict:
        user = prompts.answer_user(state["question"], state["context"], state.get("feedback", []))
        draft = llm.complete(prompts.ANSWER_SYSTEM, user).strip()
        return {"draft": draft, "_note": f"{len(draft)} chars"}

    def check(state: AgentState) -> dict:
        ctx = {c["id"]: c["text"] for c in state["context"]}
        report = check_grounding(state["draft"], ctx, deps.min_support)
        attempts = state.get("attempts", 0) + 1
        return {"grounding": report.to_dict(), "attempts": attempts,
                "_note": f"passed={report.passed} support={report.support} issues={len(report.issues)}"}

    def refine(state: AgentState) -> dict:
        issues = state["grounding"]["issues"]
        raw = llm.complete(prompts.REWRITE_SYSTEM, prompts.rewrite_user(state["question"], issues, state["queries"]))
        try:
            new = [q for q in parse_json_object(raw).get("queries", []) if isinstance(q, str)]
        except ValueError:
            new = []
        queries = _dedupe(new + state["queries"])[:4]
        return {"queries": queries, "feedback": issues, "_note": f"queries={queries}"}

    def human_review(state: AgentState) -> dict:
        from langgraph.types import interrupt

        decision = interrupt({
            "question": state["question"],
            "draft": state["draft"],
            "issues": state["grounding"]["issues"],
            "sources": [c["id"] for c in state["context"]],
        }) or {}
        action = decision.get("action", "reject")
        if action == "approve":
            final, status = state["draft"], "approved_by_reviewer"
        elif action == "edit" and decision.get("answer"):
            final, status = decision["answer"], "edited_by_reviewer"
        else:
            final, status = REFUSAL + " The question has been sent to the implementation team.", "escalated"
        return {"final_answer": final, "status": status, "review": decision, "_note": action}

    def finalize(state: AgentState) -> dict:
        if state.get("status") in REVIEW_STATUSES:
            return {"_note": "kept reviewer decision"}
        refused = state["grounding"].get("refused", False)
        return {"final_answer": state["draft"], "status": "refused" if refused else "answered"}

    raw = dict(plan=plan, lookup_config=lookup_config, retrieve=retrieve, answer=answer, check=check,
               refine=refine, human_review=human_review, finalize=finalize)
    return SimpleNamespace(**{name: deps.tracer.wrap(name, fn) for name, fn in raw.items()})
