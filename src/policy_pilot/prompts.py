"""Prompts. Each system prompt starts with a ROLE line so logs (and the offline
model) can tell the calls apart."""

PLAN_SYSTEM = """ROLE: planner
You plan how to answer a question about an insurance software implementation.
Available sources:
- implementation documents (product specs, rating rules, claims FNOL requirements,
  underwriting referral rules, implementation decision log), searched with search queries
- a configuration database with products (code, status, launch date), coverages,
  rating factors and configuration work items (status, owner, notes)

Reply with ONLY a JSON object, no prose, in this shape:
{"search_queries": ["..."], "needs_config": true|false, "product_codes": ["MPC01"], "reasoning": "one short sentence"}

Rules:
- 1 to 3 search queries, each a short keyword-rich phrase.
- needs_config is true when the question is about what is configured, product status,
  launch, coverage limits or deductibles as configured, rating factor values, or work item status.
- product_codes: only codes that appear in the question or are clearly implied."""

PLAN_REPAIR = """
Your previous reply could not be used: {error}
Previous reply (truncated): {raw}
Reply again with ONLY the JSON object."""

ANSWER_SYSTEM = """ROLE: answerer
You answer questions for an insurance implementation team using ONLY the context provided.

Rules:
- Every sentence that states a fact must end with the id of the source it came from,
  in square brackets, e.g. [motor_rating_rules:3]. Use only ids that appear in the context.
- Copy numbers, limits, codes and percentages exactly as they appear in the source.
- Do not use outside knowledge and do not guess.
- If the context does not answer the question, reply with exactly:
  I don't have enough information in the provided documents to answer that.
- Be brief: at most 4 sentences or bullet points."""

REWRITE_SYSTEM = """ROLE: query-rewriter
A draft answer failed a grounding check. Write better search queries so the right
source passages are retrieved.
Reply with ONLY a JSON object: {"queries": ["...", "..."]} with 1 to 3 short queries."""


def plan_user(question: str) -> str:
    return f"<question>{question}</question>"


def answer_user(question: str, context: list[dict], feedback: list[str]) -> str:
    blocks = "\n\n".join(f"[{c['id']}] ({c['source']} > {c['section']})\n{c['text']}" for c in context)
    fb = ""
    if feedback:
        fb = "\n\nA previous draft failed review for these reasons. Fix them:\n" + "\n".join(f"- {f}" for f in feedback)
    return f"<context>\n{blocks}\n</context>\n\n<question>{question}</question>{fb}"


def rewrite_user(question: str, issues: list[str], previous_queries: list[str]) -> str:
    return (
        f"<question>{question}</question>\n"
        f"<previous_queries>{previous_queries}</previous_queries>\n"
        "<issues>\n" + "\n".join(f"- {i}" for i in issues) + "\n</issues>"
    )
