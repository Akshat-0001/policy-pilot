"""Model adapters. The agent only needs `complete(system, user) -> str`, which keeps
providers swappable and makes the graph easy to test with fake models."""

from __future__ import annotations

import os
from typing import Protocol


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class AnthropicLLM:
    def __init__(self, model: str | None = None, max_tokens: int = 1024):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or "claude-haiku-5-5"
        self.max_tokens = max_tokens
        self.name = f"anthropic:{self.model}"

    def complete(self, system: str, user: str) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(getattr(b, "text", "") for b in resp.content)


class OpenAICompatibleLLM:
    """OpenAI, or any OpenAI-compatible API (Groq, xAI Grok, OpenRouter, a local
    server) by setting OPENAI_BASE_URL and OPENAI_API_KEY."""

    def __init__(self, model: str | None = None):
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model or "gpt-4o-mini"
        self.name = f"openai:{self.model}"

    def complete(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""


def get_llm(provider: str = "auto", model: str | None = None) -> LLM:
    if provider == "auto":
        if os.getenv("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        else:
            provider = "offline"
    if provider == "anthropic":
        return AnthropicLLM(model)
    if provider == "openai":
        return OpenAICompatibleLLM(model)
    if provider == "offline":
        from .offline_llm import ExtractiveLLM

        return ExtractiveLLM()
    raise ValueError(f"Unknown provider {provider!r}: use auto, anthropic, openai or offline")


_TRANSIENT_NAMES = ("RateLimit", "APIConnection", "APITimeout", "InternalServer", "Overloaded", "ServiceUnavailable")


def is_transient_error(exc: BaseException) -> bool:
    """Errors worth retrying: network problems, timeouts, rate limits, 5xx."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    return any(n in type(exc).__name__ for n in _TRANSIENT_NAMES)
