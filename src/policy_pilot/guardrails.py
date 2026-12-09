"""Guardrails that run on every answer and on every SQL query the agent sends.

Grounding check, per sentence of the draft answer:
  * it must cite at least one source, and every cited id must be in the retrieved context
  * most of its content words must appear in the cited sources (lexical support)
  * every number in it must appear in the cited sources. In insurance a wrong
    deductible or limit is the most harmful hallucination, so this is a hard fail.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .text import content_tokens, numbers, split_sentences

REFUSAL = "I don't have enough information in the provided documents to answer that."
CITATION = re.compile(r"\[([A-Za-z0-9_\-]+:\d+)\]")


class UnsafeSQLError(Exception):
    pass


_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|truncate|grant)\b",
    re.IGNORECASE,
)


def guard_sql(sql: str) -> str:
    """Allow a single read-only SELECT (or WITH ... SELECT). The database connection is
    also opened read-only, so this is the first of two locks, not the only one."""
    s = sql.strip().rstrip(";").strip()
    if not s:
        raise UnsafeSQLError("Empty query.")
    if "--" in s or "/*" in s:
        raise UnsafeSQLError("SQL comments are not allowed.")
    if ";" in s:
        raise UnsafeSQLError("Only one statement is allowed.")
    if not re.match(r"^(select|with)\b", s, re.IGNORECASE):
        raise UnsafeSQLError("Only SELECT queries are allowed.")
    if _FORBIDDEN_SQL.search(s):
        raise UnsafeSQLError("Query contains a write or admin keyword.")
    return s


@dataclass
class GroundingReport:
    passed: bool
    refused: bool = False
    support: float = 0.0
    issues: list[str] = field(default_factory=list)
    checked_sentences: int = 0
    citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def is_refusal(answer: str) -> bool:
    return "don't have enough information" in answer.lower()


def _short(s: str, n: int = 70) -> str:
    return s if len(s) <= n else s[: n - 3] + "..."


def check_grounding(answer: str, context: dict[str, str], min_support: float = 0.6) -> GroundingReport:
    answer = answer.strip()
    if not answer:
        return GroundingReport(passed=False, issues=["Empty answer."])
    if is_refusal(answer):
        return GroundingReport(passed=True, refused=True, support=1.0)

    issues: list[str] = []
    supports: list[float] = []
    all_cites: list[str] = []

    for sentence in split_sentences(answer):
        cites = CITATION.findall(sentence)
        all_cites.extend(cites)
        claim = CITATION.sub("", sentence).strip()
        tokens = content_tokens(claim)
        if len(tokens) < 3:
            continue  # headings, connectors, very short fragments

        if not cites:
            issues.append(f'No citation for: "{_short(claim)}"')
            supports.append(0.0)
            continue
        unknown = sorted({c for c in cites if c not in context})
        if unknown:
            issues.append(f"Cites sources that were not retrieved: {', '.join(unknown)}")
            supports.append(0.0)
            continue

        source = " ".join(context[c] for c in cites)
        source_tokens = set(content_tokens(source))
        support = sum(t in source_tokens for t in tokens) / len(tokens)
        supports.append(support)

        missing = sorted(numbers(claim) - numbers(source))
        if missing:
            issues.append(f'Numbers {missing} are not in the cited source for: "{_short(claim)}"')
        if support < min_support:
            issues.append(f'Weak support ({support:.2f}) for: "{_short(claim)}"')

    valid = [c for c in all_cites if c in context]
    if not supports:
        if not valid:
            issues.append("Answer has no valid citation.")
        support = 1.0 if valid else 0.0
    else:
        support = sum(supports) / len(supports)

    return GroundingReport(
        passed=not issues,
        support=round(support, 3),
        issues=issues,
        checked_sentences=len(supports),
        citations=sorted(set(all_cites)),
    )
