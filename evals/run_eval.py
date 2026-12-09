"""Evaluate retrieval and answer quality on evals/dataset.jsonl.

    python evals/run_eval.py --mode retrieval              # fast, no model calls
    python evals/run_eval.py --mode full                   # runs the agent end to end
    python evals/run_eval.py --mode full --update-baseline # accept current scores

Metrics
  retrieval_recall   share of expected source documents found in the top-k chunks
  answer_accuracy    answerable questions answered (not refused) and containing every must_include string
  refusal_accuracy   out-of-scope questions correctly refused
  grounded_rate      answers that passed the grounding guardrail without human review
  escalation_rate    runs that ended in human review

The run fails (exit 1) if any metric drops more than --max-drop below the baseline
for the same mode and model, which is how CI catches regressions.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from policy_pilot.agent import Agent, build_deps  # noqa: E402
from policy_pilot.settings import load_settings  # noqa: E402
from policy_pilot.tools import config_to_chunks  # noqa: E402

HIGHER_IS_BETTER = ["retrieval_recall", "answer_accuracy", "refusal_accuracy", "grounded_rate"]


def norm(s: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", s).lower()


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["retrieval", "full"], default="full")
    ap.add_argument("--provider", default=None, help="auto | anthropic | openai | offline")
    ap.add_argument("--model", default=None)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--dataset", type=Path, default=HERE / "dataset.jsonl")
    ap.add_argument("--baseline", type=Path, default=HERE / "baseline.json")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--max-drop", type=float, default=0.05)
    args = ap.parse_args()

    settings = load_settings(llm_provider=args.provider, model=args.model, runs_dir=None)
    deps = build_deps(settings)
    agent = Agent(deps) if args.mode == "full" else None
    items = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]

    rows = []
    for item in items:
        q, expected = item["question"], set(item["expected_sources"])
        hits = deps.toolbox.search_docs(q, k=args.k)
        found = {h["doc"] for h in hits}
        if "config_db" in expected:  # config lookups are found by product code, not search
            codes = re.findall(r"\b[A-Z]{3}\d{2}\b", q)
            if any(c["doc"] == "config_db" and "No product" not in c["text"]
                   for code in codes for c in config_to_chunks(deps.toolbox.get_product_config(code))):
                found.add("config_db")
        row = {"id": item["id"], "retrieval_recall": len(expected & found) / len(expected) if expected else None}

        if agent:
            t0 = time.perf_counter()
            res = agent.ask(q)
            row["latency_ms"] = round((time.perf_counter() - t0) * 1000)
            refused = res["status"] in {"refused", "escalated"}
            answer = norm(res["final_answer"])
            if item["should_refuse"]:
                row["refusal_ok"] = refused
            else:
                row["answer_ok"] = (not refused) and all(norm(m) in answer for m in item["must_include"])
            row["grounded"] = res["status"] in {"answered", "refused"}
            row["escalated"] = res["status"] == "escalated"
            row["status"] = res["status"]
            row["answer"] = res["final_answer"]
        rows.append(row)

    metrics = {"retrieval_recall": mean(r["retrieval_recall"] for r in rows)}
    if agent:
        metrics |= {
            "answer_accuracy": mean(r.get("answer_ok") for r in rows),
            "refusal_accuracy": mean(r.get("refusal_ok") for r in rows),
            "grounded_rate": mean(r["grounded"] for r in rows),
            "escalation_rate": mean(r["escalated"] for r in rows),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / len(rows)),
        }
    key = f"{args.mode}:{deps.llm.name if agent else 'retrieval'}"

    print(f"\nEval: {key}  ({len(items)} questions, k={args.k})\n")
    print("| metric | value |\n|---|---|")
    for name, value in metrics.items():
        print(f"| {name} | {value} |")
    if agent:
        print("\n| id | status | ok |\n|---|---|---|")
        for r in rows:
            ok = r.get("answer_ok", r.get("refusal_ok"))
            print(f"| {r['id']} | {r['status']} | {'yes' if ok else 'NO'} |")

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"{key.replace(':', '_')}.json").write_text(json.dumps({"key": key, "metrics": metrics, "rows": rows}, indent=2))

    baselines = json.loads(args.baseline.read_text()) if args.baseline.exists() else {}
    if args.update_baseline:
        baselines[key] = {m: metrics[m] for m in HIGHER_IS_BETTER if metrics.get(m) is not None}
        args.baseline.write_text(json.dumps(baselines, indent=2) + "\n")
        print(f"\nBaseline updated for {key}.")
        return 0

    base = baselines.get(key)
    if not base:
        print(f"\nNo baseline for {key}; run with --update-baseline to set one.")
        return 0
    drops = [f"{m}: {metrics[m]} < baseline {v}" for m, v in base.items()
             if metrics.get(m) is not None and metrics[m] < v - args.max_drop]
    if drops:
        print("\nREGRESSION:\n  " + "\n  ".join(drops))
        return 1
    print(f"\nNo regression against baseline ({key}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
