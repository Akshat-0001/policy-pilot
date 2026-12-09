"""Small text helpers shared by retrieval, guardrails and the offline model."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be been by can could do does for from get got has have how
    i if in into is it its may me must my no not of on or our should so than that the
    their them then there these they this to under up was we what when where which who
    whom why will with would you your about any also all after before only per out over
    tell give show please""".split()
)

_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d)")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?")
# End of sentence, but not after an initial ("P. Das") or "e.g." / "i.e.".
_SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\b[A-Z]\.)(?<!\be\.g\.)(?<!\bi\.e\.)\s+(?=[A-Z0-9])")


def normalize(text: str) -> str:
    """Lowercase and drop thousands separators so '7,50,000' and '750000' match."""
    return _DIGIT_COMMA.sub("", text).lower()


def stem(token: str) -> str:
    """Very light plural stemming. Good enough to match 'brokers' with 'broker'."""
    if not token.isalpha() or len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("s") and not token.endswith(("ss", "us", "is")):
        token = token[:-1]
    # Crude suffix folding, applied the same way to questions and documents,
    # so 'acknowledged', 'acknowledge' and 'acknowledging' all match.
    if token.endswith("ing") and len(token) > 5:
        token = token[:-3]
    elif token.endswith("ed") and len(token) > 5:
        token = token[:-2]
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(normalize(text))]


def content_tokens(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(normalize(text)) if t not in STOPWORDS]


def numbers(text: str) -> set[str]:
    """Numbers that appear in the text, normalised ('2,000' -> '2000', '1.00' -> '1')."""
    out = set()
    for n in _NUMBER.findall(_DIGIT_COMMA.sub("", text)):
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.add(n)
    return out


def split_sentences(text: str) -> list[str]:
    """Split on line breaks and sentence ends. A citation like '[doc:1]' that follows
    a full stop stays with the sentence before it."""
    parts: list[str] = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        if not line:
            continue
        parts.extend(p.strip() for p in _SENTENCE_END.split(line) if p.strip())
    return parts
