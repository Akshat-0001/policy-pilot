# policy-pilot: notes for Claude Code

LangGraph agent (plan -> lookup_config -> retrieve -> answer -> check -> refine/human_review -> finalize)
with hybrid RAG (BM25 + vectors, RRF), an MCP server, grounding/SQL guardrails, JSONL tracing and evals.
See README.md for the full design.

## Status
- 33 tests pass, but the graph was only run against a LangGraph stand-in (no network where it was built).
  First thing: `pip install -e ".[dev]"` then `pytest -q` against the real langgraph and fix anything that breaks.
- Offline eval baseline is in evals/baseline.json (answer_accuracy 0.769 with the offline extractive model).

## Commands
- `policy-pilot ingest` builds .index/ (chunks, vectors, config.db)
- `policy-pilot ask "..." --trace` (provider via PP_LLM_PROVIDER; offline needs no key)
- `python evals/run_eval.py --mode full` fails on regression vs baseline
- `policy-pilot serve-mcp` runs the MCP server over stdio

## Conventions
- Node functions live in nodes.py and stay testable without LangGraph; wiring only in graph.py.
- Every factual sentence in an answer cites [doc:n]; numbers must match the cited source.
- Keep tests offline: use the offline model or ScriptedLLM from tests/conftest.py.
