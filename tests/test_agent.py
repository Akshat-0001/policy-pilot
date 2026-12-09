"""End-to-end tests of the LangGraph agent, using scripted models to force each path."""

import json

import pytest

pytest.importorskip("langgraph")

from conftest import ScriptedLLM  # noqa: E402
from policy_pilot.agent import Agent  # noqa: E402
from policy_pilot.guardrails import REFUSAL  # noqa: E402

PLAN = json.dumps({"search_queries": ["NCB discount claim-free years"], "needs_config": False, "product_codes": []})
GOOD = "After 3 claim-free years the NCB discount is 35%. [motor_rating_rules:3]"
BAD = "After 3 claim-free years the NCB discount is 40%. [motor_rating_rules:3]"
REWRITE = json.dumps({"queries": ["no claim bonus table"]})


def nodes_run(result):
    return [e["node"] for e in result["trace"]]


def test_offline_model_answers_with_citation(deps):
    result = Agent(deps).ask("What NCB discount applies after 3 claim-free years?")
    assert result["status"] == "answered"
    assert "35%" in result["final_answer"] and "[motor_rating_rules:" in result["final_answer"]
    assert result["grounding"]["passed"]


def test_config_questions_route_through_lookup(deps):
    result = Agent(deps).ask("What is the status of the HCT01 policy schedule template?")
    assert "lookup_config" in nodes_run(result)
    assert "blocked" in result["final_answer"]


def test_out_of_scope_question_is_refused(deps):
    result = Agent(deps).ask("What commission do brokers get on travel insurance?")
    assert result["status"] == "refused"


def test_bad_draft_is_retried_then_passes(deps):
    deps.llm = ScriptedLLM(planner=[PLAN], answerer=[BAD, GOOD], query_rewriter=[REWRITE])
    result = Agent(deps).ask("What NCB discount applies after 3 claim-free years?")
    assert result["status"] == "answered" and result["attempts"] == 2
    assert nodes_run(result).count("refine") == 1


def test_persistent_failure_goes_to_human_review(deps):
    deps.llm = ScriptedLLM(planner=[PLAN], answerer=[BAD], query_rewriter=[REWRITE])
    seen = {}

    def reviewer(payload):
        seen.update(payload)
        return {"action": "edit", "answer": GOOD}

    result = Agent(deps).ask("What NCB discount applies after 3 claim-free years?", reviewer=reviewer)
    assert seen["draft"] == BAD and any("40" in i for i in seen["issues"])
    assert result["status"] == "edited_by_reviewer" and result["final_answer"] == GOOD


def test_rejected_review_escalates(deps):
    deps.llm = ScriptedLLM(planner=[PLAN], answerer=[BAD], query_rewriter=[REWRITE])
    result = Agent(deps).ask("What NCB discount applies after 3 claim-free years?")  # default reviewer rejects
    assert result["status"] == "escalated" and result["final_answer"].startswith(REFUSAL)


def test_invalid_plan_json_is_repaired(deps):
    deps.llm = ScriptedLLM(planner=["Sure! Here's my plan...", PLAN], answerer=[GOOD])
    result = Agent(deps).ask("What NCB discount applies after 3 claim-free years?")
    assert result["trace"][0]["note"].startswith("repaired")


def test_unrepairable_plan_falls_back(deps):
    deps.llm = ScriptedLLM(planner=["not json"], answerer=[GOOD])
    result = Agent(deps).ask("What NCB discount applies after 3 claim-free years?")
    assert result["trace"][0]["note"].startswith("fallback")
    assert result["status"] == "answered"


def test_transient_model_error_is_retried(deps):
    deps.llm = ScriptedLLM(planner=[PLAN], answerer=[ConnectionError("network blip"), GOOD])
    result = Agent(deps).ask("What NCB discount applies after 3 claim-free years?")
    assert result["status"] == "answered"
    assert deps.llm.calls.count("answerer") == 2


def test_trace_written_to_runs_dir(deps, settings):
    Agent(deps).ask("Where is GST calculated?")
    files = list(settings.runs_dir.glob("*.jsonl"))
    assert files
    events = [json.loads(line) for line in files[-1].read_text().splitlines()]
    assert events[0]["event"] == "run_start" and events[-1]["event"] == "run_end"
