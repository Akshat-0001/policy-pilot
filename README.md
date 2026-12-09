# policy-pilot

An AI agent that answers questions about an insurance software implementation, such as *"What NCB discount applies after 3 claim-free years?"* or *"Why is HCT01 not live yet?"*. It searches the project documents and the product configuration database, cites every fact, and refuses or escalates to a human when it can't back up its answer.

Insurance implementations involve hundreds of requirement documents and thousands of configuration decisions. A wrong deductible or limit in an answer is worse than no answer, so this project is mostly about the parts around the model: retrieval, tools, guardrails, retries, human review and evals.

Built with **LangGraph**, **hybrid RAG** (BM25 + vectors), an **MCP server**, and a test and eval suite that runs in CI without API keys.

## What it does

```mermaid
flowchart LR
    START([question]) --> plan
    plan -->|needs config data| lookup_config
    plan -->|docs only| retrieve
    lookup_config --> retrieve
    retrieve --> answer --> check
    check -->|grounded| finalize
    check -->|failed, attempts left| refine --> retrieve
    check -->|still failing| human_review --> finalize
    finalize --> END([answer + citations])
```

| Node | What happens |
|---|---|
| `plan` | The model returns a JSON plan: search queries, whether config data is needed, product codes. Invalid JSON gets one repair attempt, then a safe fallback plan. |
| `lookup_config` | Pulls the product, coverages, rating factors and work items for each product code from SQLite (read-only). |
| `retrieve` | Hybrid search over chunked documents. BM25 and vector rankings are merged with reciprocal rank fusion. The search widens on each retry. |
| `answer` | The model answers only from the retrieved context and cites a source id after every fact, e.g. `[motor_rating_rules:3]`. |
| `check` | Grounding guardrail (below). |
| `refine` | Rewrites the search queries using the guardrail's complaints, then loops back. |
| `human_review` | LangGraph `interrupt()`. A person sees the draft and the issues and can approve, edit or reject. Rejected questions are escalated, never answered. |

Model calls (`plan`, `answer`, `refine`) have a LangGraph `RetryPolicy` with backoff for network errors, timeouts, rate limits and 5xx errors.

### Guardrails

Every draft answer is checked sentence by sentence before anyone sees it:

- every factual sentence must cite a source, and the source must be one that was actually retrieved, so invented citations fail
- most of the sentence's content words must appear in the cited source
- **every number in the sentence must appear in the cited source.** "NCB is 40%" with a citation to a table that says 35% is a hard fail.

SQL from the agent or an MCP client goes through two locks: a guard that only allows a single `SELECT`/`WITH` (no comments, no stacked statements, no write keywords), and a database connection opened in SQLite read-only mode, so even a query that slips past the guard can't write.

### MCP server

The same tools the agent uses are exposed over MCP, so Claude Desktop, Claude Code or Cursor can use them directly:

- `search_docs(query, k)`: hybrid search with citable ids
- `get_product_config(product_code)`
- `run_config_query(sql)`: read-only, guarded
- `describe_config_schema()`

```json
{
  "mcpServers": {
    "policy-pilot": { "command": "policy-pilot", "args": ["serve-mcp"] }
  }
}
```

Works with both MCP Python SDK 1.x (`FastMCP`) and 2.x (`MCPServer`).

### Tracing

Each node run is logged as a JSON line in `runs/<run_id>.jsonl` with duration, status and a short note (which plan path was taken, how many chunks were retrieved, why the check failed). `--trace` prints it in the terminal. Set `LANGSMITH_TRACING=true` to also send full traces to LangSmith.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,anthropic]"      # or ".[dev,openai]"
cp .env.example .env                   # add ANTHROPIC_API_KEY or OPENAI_API_KEY

policy-pilot ingest
policy-pilot ask "What is the burglary deductible on home contents cover?" --trace
```

Example run (offline model):

```text
$ policy-pilot ask "Which motor claims qualify for fast-track processing?" --trace

- Motor own damage claims estimated under INR 50,000 with no injuries qualify for fast-track processing. [claims_fnol:3]

status: answered | model: offline:extractive | grounded: True (support 1.0) | attempts: 1

trace:
  plan                0.4 ms  parsed; config=False; codes=[]
  retrieve            0.5 ms  5 doc chunks, 0 config chunks, k=5
  answer              0.5 ms  120 chars
  check               0.1 ms  passed=True support=1.0 issues=0
  finalize            0.0 ms
```

With no API key it runs on a built-in **offline extractive model**. That model doesn't generate text; it picks the context sentences that best match the question and cites them. It keeps tests and CI free and deterministic, and gives the evals a floor to compare real models against.

Any OpenAI-compatible API works through `OPENAI_BASE_URL` (Groq, xAI Grok, OpenRouter, a local server).

## Evals

`evals/dataset.jsonl` has 16 questions: 13 answerable ones with expected sources and strings the answer must contain, and 3 out-of-scope ones that must be refused.

```bash
python evals/run_eval.py --mode retrieval     # retrieval only, no model calls
python evals/run_eval.py --mode full          # whole agent, end to end
python evals/run_eval.py --mode full --provider anthropic --update-baseline
```

Current baseline (offline extractive model):

| metric | value |
|---|---|
| retrieval recall@5 | 1.00 |
| answer accuracy | 0.77 |
| refusal accuracy | 1.00 |
| grounded rate | 1.00 |

The 3 misses are paraphrase questions. For example, "free-look period" is asked about but the answer sits under "Cancellations", and an extractive model can't bridge that. A real LLM should close most of that gap, and the eval shows by how much.

The eval exits with code 1 if any metric drops more than 0.05 below the saved baseline for the same model. CI runs it on every push.

## Tests

```bash
pytest -q
```

33 tests cover chunking, retrieval, SQL guard and read-only DB, grounding rules (wrong numbers, invented citations, uncited claims, initials like "P. Das" not splitting a sentence), and the graph itself. Scripted fake models force each path: retry after a bad draft, escalation to human review, edit and reject decisions, plan JSON repair and fallback, and a transient network error being retried.

## Project layout

```
src/policy_pilot/
  graph.py         LangGraph wiring, retry policy, checkpointer
  nodes.py         state and node functions (testable without the graph)
  agent.py         ingest, dependency setup, run with human-review loop
  retrieval.py     BM25, embedders, hybrid index with RRF
  ingest.py        markdown/PDF loading, heading-aware chunking
  guardrails.py    grounding check, SQL guard
  config_db.py     read-only SQLite access
  tools.py         toolbox shared by the agent and MCP server
  mcp_server.py    MCP server
  llm.py           Anthropic / OpenAI-compatible adapters, transient-error detection
  offline_llm.py   deterministic extractive model for tests and CI
  tracing.py       per-node JSONL traces
evals/             dataset, runner, baseline
data/              sample documents and config seed (fictional insurer)
```

## Notes and limits

- The documents and config data are made up, for a fictional insurer called Northwind Mutual. They're realistic in shape, not real products.
- The default embedder is a hashing embedder, so everything runs offline. Set `PP_EMBEDDINGS=openai` and re-run `ingest` for real semantic search.
- The grounding check is lexical. It catches wrong numbers and unsupported claims well, but it can't catch a sentence that reuses the source's words to say something different. An LLM-as-judge check would be the next layer.
- The in-memory checkpointer means a paused human review lives only as long as the process. A SQLite or Postgres checkpointer would make reviews survive restarts.
