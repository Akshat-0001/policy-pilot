"""A deterministic, extractive stand-in for an LLM.

It lets the whole graph run with no API key (demos, unit tests, CI). It does not
generate text: it picks the context sentences or table rows that best overlap the
question and cites them. Answers are stiff but always grounded, which makes it a
useful floor to compare real models against in the evals.
"""

from __future__ import annotations

import json
import re

from .guardrails import REFUSAL
from .text import content_tokens

_CODE = re.compile(r"\b[A-Z]{3}\d{2}\b")
_CONFIG_WORDS = {"status", "configured", "config", "configuration", "live", "launch", "uat",
                 "owner", "blocked", "item", "work"}
MIN_OVERLAP = 0.5


class ExtractiveLLM:
    name = "offline:extractive"

    def complete(self, system: str, user: str) -> str:
        role = system.splitlines()[0] if system else ""
        question = _between(user, "<question>", "</question>")
        if role.startswith("ROLE: planner"):
            return self._plan(question)
        if role.startswith("ROLE: query-rewriter"):
            return json.dumps({"queries": [question]})
        if role.startswith("ROLE: answerer"):
            return self._answer(question, _between(user, "<context>", "</context>"))
        raise ValueError(f"ExtractiveLLM got an unknown prompt role: {role!r}")

    def _plan(self, question: str) -> str:
        codes = sorted(set(_CODE.findall(question)))
        needs_config = bool(codes) and bool(_CONFIG_WORDS & set(content_tokens(question)))
        return json.dumps({
            "search_queries": [question],
            "needs_config": needs_config,
            "product_codes": codes,
            "reasoning": "offline keyword plan",
        })

    def _answer(self, question: str, context: str) -> str:
        q = set(content_tokens(question))
        if not q:
            return REFUSAL
        candidates = []
        for order, (cid, unit) in enumerate(_units(context)):
            hit = q & set(content_tokens(unit))
            score = len(hit) / len(q)
            if len(hit) >= 2 and score >= MIN_OVERLAP:
                candidates.append((-score, order, cid, unit))
        if not candidates:
            return REFUSAL
        picked = sorted(candidates)[:2]
        return "\n".join(f"- {unit.rstrip('.')}. [{cid}]" for _, _, cid, unit in sorted(picked, key=lambda p: p[1]))


def _between(text: str, start: str, end: str) -> str:
    i, j = text.find(start), text.find(end)
    return text[i + len(start): j].strip() if i != -1 and j != -1 else ""


def _units(context: str):
    """Yield (chunk_id, unit) where a unit is a sentence, a bullet, or a table row
    written out with its column headers."""
    for block in re.split(r"\n(?=\[[A-Za-z0-9_\-]+:\d+\] \()", context):
        m = re.match(r"\[([A-Za-z0-9_\-]+:\d+)\] \(([^\n]*)\)\n(.*)", block, re.S)
        if not m:
            continue
        cid, body = m.group(1), m.group(3)
        header = None
        for line in body.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if all(set(c) <= set("-: ") for c in cells):
                    continue
                if header is None:
                    header = cells
                    continue
                yield cid, "; ".join(f"{h}: {c}" for h, c in zip(header, cells))
                continue
            header = None
            if "=" in line and ";" in line:  # a config row: keep it whole
                yield cid, line.lstrip("- ")
                continue
            for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line.lstrip("- ")):
                if sent:
                    yield cid, sent
