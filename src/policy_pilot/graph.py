"""LangGraph wiring for the agent."""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from .llm import is_transient_error
from .nodes import AgentState, Deps, make_nodes, make_route_after_check, route_after_plan


def build_graph(deps: Deps, checkpointer=None):
    n = make_nodes(deps)
    # Model calls get retried with backoff on network errors, timeouts, 429s and 5xx.
    llm_retry = RetryPolicy(max_attempts=3, initial_interval=deps.retry_initial_interval,
                            retry_on=is_transient_error)

    g = StateGraph(AgentState)
    g.add_node("plan", n.plan, retry_policy=llm_retry)
    g.add_node("lookup_config", n.lookup_config)
    g.add_node("retrieve", n.retrieve)
    g.add_node("answer", n.answer, retry_policy=llm_retry)
    g.add_node("check", n.check)
    g.add_node("refine", n.refine, retry_policy=llm_retry)
    g.add_node("human_review", n.human_review)
    g.add_node("finalize", n.finalize)

    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route_after_plan, ["lookup_config", "retrieve"])
    g.add_edge("lookup_config", "retrieve")
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", "check")
    g.add_conditional_edges("check", make_route_after_check(deps.max_attempts),
                            ["finalize", "refine", "human_review"])
    g.add_edge("refine", "retrieve")
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", END)

    # A checkpointer is required for interrupt()/resume (the human review step).
    return g.compile(checkpointer=checkpointer or InMemorySaver())
