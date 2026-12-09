"""Command line interface.

    policy-pilot ingest
    policy-pilot ask "What NCB discount applies after 3 claim-free years?" --trace
    policy-pilot serve-mcp
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .agent import Agent, build_deps, ingest, reject_all
from .settings import load_settings


def interactive_reviewer(payload: dict) -> dict:
    print("\n--- Human review needed: the draft failed the grounding check ---")
    print(f"Question: {payload['question']}\n\nDraft:\n{payload['draft']}\n\nIssues:")
    for issue in payload["issues"]:
        print(f"  - {issue}")
    while True:
        choice = input("\n[a]pprove, [e]dit or [r]eject? ").strip().lower()[:1]
        if choice == "a":
            return {"action": "approve", "reviewer": "cli"}
        if choice == "r":
            return {"action": "reject", "reviewer": "cli"}
        if choice == "e":
            return {"action": "edit", "answer": input("Corrected answer: ").strip(), "reviewer": "cli"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="policy-pilot")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ingest", help="chunk and index documents, build the config DB")

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--provider", choices=["auto", "anthropic", "openai", "offline"])
    ask.add_argument("--model")
    ask.add_argument("--trace", action="store_true", help="print the node-by-node trace")
    ask.add_argument("--no-review", action="store_true", help="escalate instead of asking for review")
    ask.add_argument("--json", action="store_true", help="print the full final state as JSON")

    sub.add_parser("serve-mcp", help="run the MCP server over stdio")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)

    if args.cmd == "ingest":
        print(json.dumps(ingest(load_settings()), indent=2))
        return 0

    if args.cmd == "serve-mcp":
        from .mcp_server import build_server

        build_server(build_deps(load_settings(llm_provider="offline")).toolbox).run()
        return 0

    settings = load_settings(llm_provider=args.provider, model=args.model)
    deps = build_deps(settings)
    reviewer = reject_all if args.no_review or not sys.stdin.isatty() else interactive_reviewer
    result = Agent(deps).ask(args.question, reviewer=reviewer)

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return 0
    print(f"\n{result['final_answer']}\n")
    g = result["grounding"]
    print(f"status: {result['status']} | model: {deps.llm.name} | grounded: {g['passed']} "
          f"(support {g['support']}) | attempts: {result['attempts']}")
    if args.trace:
        print("\ntrace:")
        for e in result.get("trace", []):
            print(f"  {e['node']:<14} {e['ms']:>8} ms  {e.get('note') or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
