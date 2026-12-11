"""Routing tiers, token budgets and settings. `routing.json` (written by `reviewbot eval --ship`)
overrides the defaults so the shipped config is whatever won the quality-vs-cost eval."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path.cwd() / ".env")

# Models that support the server-side refusal fallback (`fallbacks: "default"`).
SERVER_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}


@dataclass
class Tier:
    name: str
    model: str
    effort: str          # low | medium | high | xhigh | max
    max_output_tokens: int

    def label(self) -> str:
        return f"{self.model}@{self.effort}"


def detect_provider() -> str:
    """REVIEWBOT_PROVIDER wins; else Claude if Anthropic creds are set, else Gemini if a Google key is."""
    explicit = os.getenv("REVIEWBOT_PROVIDER", "").strip().lower()
    if explicit in ("anthropic", "gemini"):
        return explicit
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        return "anthropic"
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    return "anthropic"


def default_tiers(provider: str | None = None) -> dict[str, "Tier"]:
    if (provider or detect_provider()) == "gemini":
        # Gemini counts thinking tokens against max_output_tokens, so budgets are larger.
        return {
            "small": Tier("small", "gemini-2.5-flash-lite", "low", 8_000),
            "medium": Tier("medium", "gemini-3.8-flash", "low", 16_000),
            "large": Tier("large", "gemini-4-carbon", "low", 32_000),
        }
    return {
        "small": Tier("small", "claude-haiku-5-5", "low", 4_000),
        "medium": Tier("medium", "claude-sonnet-5-5", "medium", 8_000),
        "large": Tier("large", "claude-opus-5-5", "medium", 16_000),
    }


@dataclass
class RoutingConfig:
    # A diff is "small" if BOTH limits hold, "medium" likewise, else "large".
    small_max_tokens: int = 1_500
    small_max_lines: int = 80
    medium_max_tokens: int = 8_000
    medium_max_lines: int = 400
    # Paths that bump a review up one tier (risky code deserves a stronger model).
    risky_globs: list[str] = field(default_factory=lambda: [
        "*auth*", "*security*", "*crypto*", "*payment*", "*migrations/*", "*.sql",
    ])
    # Hard cap on diff tokens sent in one review (the input token budget).
    max_diff_tokens: int = 60_000
    tiers: dict[str, Tier] = field(default_factory=default_tiers)

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "RoutingConfig":
        path = Path(path or os.getenv("ROUTING_CONFIG", "routing.json"))
        cfg = cls()
        if path.exists():
            data = json.loads(path.read_text())
            tiers = data.pop("tiers", {})
            for k, v in data.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
            for name, t in tiers.items():
                cfg.tiers[name] = Tier(name=name, **{k: v for k, v in t.items() if k != "name"})
        return cfg

    def save(self, path: str | os.PathLike) -> None:
        data = asdict(self)
        Path(path).write_text(json.dumps(data, indent=2) + "\n")


@dataclass
class Settings:
    github_token: str | None = field(default_factory=lambda: os.getenv("GITHUB_TOKEN") or None)
    webhook_secret: str | None = field(default_factory=lambda: os.getenv("GITHUB_WEBHOOK_SECRET") or None)
    redis_url: str | None = field(default_factory=lambda: os.getenv("REDIS_URL") or None)
    cache_ttl: int = field(default_factory=lambda: int(os.getenv("REVIEW_CACHE_TTL_SECONDS", "604800")))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("REVIEWBOT_DATA_DIR", "data")))
