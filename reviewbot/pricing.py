"""Per-model token prices (USD per 1M tokens) and cost calculation.

Prices are Anthropic first-party API list prices. Check
https://platform.claude.com/docs/en/about-claude/pricing before relying on them for billing.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    # Above this many prompt tokens a higher rate applies (Haiku 5.5 only).
    long_context_threshold: int | None = None
    long_input: float | None = None
    long_output: float | None = None

    @property
    def cache_write_5m(self) -> float:
        return self.input * 1.25


PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(
        input=0.10, output=0.50, cache_read=0.01,
        long_context_threshold=100_000, long_input=0.50, long_output=2.50,
    ),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10),
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20),
    # Gemini API paid tier, standard (aistudio.google.com/docs/pricing, read 2026-12-11).
    # Output includes thinking tokens. Gemini 3.6/3.8 Flash list prices double on 2027-01-01.
    "gemini-2.5-flash-lite": Price(input=0.10, output=0.40, cache_read=0.01),
    "gemini-3.1-flash-lite": Price(input=0.25, output=1.50, cache_read=0.025),
    "gemini-3.5-flash-lite": Price(input=0.30, output=2.50, cache_read=0.03),
    "gemini-3.8-flash": Price(input=0.75, output=3.75, cache_read=0.075),
    "gemini-3.6-flash": Price(input=0.75, output=3.75, cache_read=0.075),
    "gemini-4-hydrogen": Price(input=1.50, output=7.50, cache_read=0.075),
    "gemini-4-neon": Price(input=3.00, output=15.00, cache_read=0.15),
    "gemini-4-carbon": Price(input=4.00, output=20.00, cache_read=0.20),
}


def price_key(model: str) -> str:
    """Map a served model id (e.g. a Gemini `model_version` like 'gemini-3.8-flash-001') to a
    price-table key."""
    if model in PRICES:
        return model
    for k in sorted(PRICES, key=len, reverse=True):
        if model.startswith(k):
            return k
    return model


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @classmethod
    def from_api(cls, usage) -> "Usage":
        return cls(
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        )

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_creation_input_tokens + other.cache_creation_input_tokens,
            self.cache_read_input_tokens + other.cache_read_input_tokens,
        )


def cost_usd(model: str, usage: Usage) -> float:
    """Cost of one request. `input_tokens` from the API excludes cached tokens."""
    p = PRICES.get(price_key(model))
    if p is None:
        raise KeyError(f"No price for model {model!r}; add it to reviewbot/pricing.py")
    in_rate, out_rate = p.input, p.output
    if p.long_context_threshold and usage.prompt_tokens > p.long_context_threshold:
        in_rate, out_rate = p.long_input or in_rate, p.long_output or out_rate
    total = (
        usage.input_tokens * in_rate
        + usage.cache_creation_input_tokens * in_rate * 1.25
        + usage.cache_read_input_tokens * p.cache_read
        + usage.output_tokens * out_rate
    )
    return total / 1_000_000
