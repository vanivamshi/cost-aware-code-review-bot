"""Step 03: route small diffs to a small model and big diffs to a larger one."""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass

from .config import RoutingConfig, Tier
from .diff import PreparedDiff

_ORDER = ["small", "medium", "large"]


@dataclass
class RouteDecision:
    tier: Tier
    reason: str


def route(diff: PreparedDiff, cfg: RoutingConfig, force_tier: str | None = None) -> RouteDecision:
    if force_tier:
        return RouteDecision(cfg.tiers[force_tier], f"forced tier={force_tier}")

    tokens, lines = diff.est_tokens, diff.changed_lines
    if tokens <= cfg.small_max_tokens and lines <= cfg.small_max_lines:
        name = "small"
    elif tokens <= cfg.medium_max_tokens and lines <= cfg.medium_max_lines:
        name = "medium"
    else:
        name = "large"
    reason = f"{tokens} est. tokens, {lines} changed lines -> {name}"

    risky = [f.path for f in diff.files if any(fnmatch.fnmatch(f.path.lower(), g) for g in cfg.risky_globs)]
    if risky and name != "large":
        name = _ORDER[_ORDER.index(name) + 1]
        reason += f"; bumped to {name} (risky paths: {', '.join(risky[:3])})"
    return RouteDecision(cfg.tiers[name], reason)
