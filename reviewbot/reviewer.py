"""Core review: route -> (response cache) -> model (cached system prompt) -> metrics."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel

from . import PROMPT_VERSION
from .config import RoutingConfig, Tier
from .diff import PreparedDiff, prepare_diff
from .pricing import Usage, cost_usd
from .prompts import REVIEW_SCHEMA, SYSTEM_PROMPT, build_user_message
from .providers import Providers
from .router import route
from .store import Store
from .telemetry import Tracer

log = logging.getLogger(__name__)


class Comment(BaseModel):
    file: str
    line: int
    severity: Literal["critical", "major", "minor", "nit"]
    category: str
    message: str
    suggestion: str = ""


class Review(BaseModel):
    summary: str
    verdict: Literal["approve", "comment", "request_changes"]
    comments: list[Comment]


class ReviewError(RuntimeError):
    pass


@dataclass
class ReviewOutcome:
    review: Review
    tier: Tier
    route_reason: str
    usage: Usage
    cost_usd: float
    latency_s: float
    response_cache_hit: bool
    skipped: list[tuple[str, str]]
    prepared: PreparedDiff
    attempts: list[dict] = field(default_factory=list)


class Reviewer:
    def __init__(self, store: Store, cfg: RoutingConfig | None = None, client=None,
                 tracer: Tracer | None = None, gemini_client=None):
        """`client` / `gemini_client`: optional pre-built Anthropic / google-genai clients."""
        self.providers = Providers(anthropic_client=client, gemini_client=gemini_client)
        self.cfg = cfg or RoutingConfig.load()
        self.store = store
        self.tracer = tracer or Tracer()

    # ------------------------------------------------------------------------------------
    def review(self, *, title: str, body: str, diff_text: str, source: str = "cli",
               force_tier: str | None = None, tier_override: Tier | None = None,
               use_cache: bool = True, record: bool = True) -> ReviewOutcome:
        prepared = prepare_diff(diff_text, self.cfg.max_diff_tokens)
        if not prepared.files:
            raise ReviewError("Nothing to review: every file was skipped "
                              f"({', '.join(p for p, _ in prepared.skipped) or 'empty diff'})")
        if tier_override:
            tier, reason = tier_override, f"override {tier_override.label()}"
        else:
            d = route(prepared, self.cfg, force_tier)
            tier, reason = d.tier, d.reason
        user_msg = build_user_message(title, body, prepared.text, prepared.skipped)
        cache_key = _cache_key(tier, user_msg)

        meta = {"source": source, "tier": tier.name, "model": tier.model, "effort": tier.effort,
                "route_reason": reason, "diff_est_tokens": prepared.est_tokens,
                "changed_lines": prepared.changed_lines, "files": len(prepared.files),
                "skipped_files": len(prepared.skipped), "prompt_version": PROMPT_VERSION}

        with self.tracer.review_trace("pr-review", {"title": title, "source": source}, meta) as span:
            t0 = time.perf_counter()
            cached = self.store.cache_get(cache_key) if use_cache else None
            if cached:
                outcome = ReviewOutcome(
                    review=Review.model_validate(cached), tier=tier, route_reason=reason,
                    usage=Usage(), cost_usd=0.0, latency_s=time.perf_counter() - t0,
                    response_cache_hit=True, skipped=prepared.skipped, prepared=prepared)
            else:
                outcome = self._call_with_escalation(tier, reason, user_msg, prepared, span, meta)
                self.store.cache_set(cache_key, outcome.review.model_dump())
            span.end(output=outcome.review.model_dump(),
                     metadata={"cost_usd": outcome.cost_usd, "latency_s": outcome.latency_s,
                               "response_cache_hit": outcome.response_cache_hit})

        if record:
            self.store.record(_record(outcome, source, title))
        return outcome

    # ------------------------------------------------------------------------------------
    def _call_with_escalation(self, tier, reason, user_msg, prepared, span, meta) -> ReviewOutcome:
        """Call the routed tier. If the output was cut off at max_tokens, retry once on the
        next tier up with its (larger) output budget. Both attempts count toward cost/latency."""
        attempts, total_usage, total_cost, t_start = [], Usage(), 0.0, time.perf_counter()
        tiers_order = ["small", "medium", "large"]
        current = tier
        while True:
            resp = self.providers.generate(current, SYSTEM_PROMPT, user_msg, REVIEW_SCHEMA)
            usage, latency, text = resp.usage, resp.latency_s, resp.text
            # Bill at the served model's rate (a refusal fallback may have served it).
            try:
                cost = cost_usd(resp.model, usage)
            except KeyError:
                cost = cost_usd(current.model, usage)
            total_usage, total_cost = total_usage + usage, total_cost + cost
            attempts.append({"model": current.model, "served_by": resp.model, "effort": current.effort,
                             "stop_reason": resp.stop_reason, "latency_s": latency,
                             "cost_usd": cost, "request_id": resp.request_id})
            span.generation(name=f"review:{current.name}", model=current.model,
                            input=[{"role": "user", "content": user_msg}], output=text,
                            usage=usage, cost_usd=cost, latency_s=latency,
                            metadata={**meta, "stop_reason": resp.stop_reason})

            if resp.stop_reason == "refusal":
                raise ReviewError(f"Model declined to review (category={resp.refusal_category})")
            if resp.stop_reason == "max_tokens":
                idx = tiers_order.index(current.name) if current.name in tiers_order else 2
                if idx < 2:
                    nxt = self.cfg.tiers[tiers_order[idx + 1]]
                    log.warning("Output hit max_tokens on %s; escalating to %s", current.label(), nxt.label())
                    reason += f"; escalated to {nxt.name} after max_tokens"
                    current = nxt
                    continue
                raise ReviewError("Review output exceeded max_tokens on the largest tier")
            if resp.stop_reason.startswith("other:"):
                raise ReviewError(f"Model stopped unexpectedly ({resp.stop_reason})")
            try:
                review = Review.model_validate_json(text)
            except Exception as e:
                raise ReviewError(f"Could not parse review JSON: {e}\n{text[:500]}") from e
            return ReviewOutcome(review=review, tier=current, route_reason=reason, usage=total_usage,
                                 cost_usd=total_cost,
                                 # model time only; excludes rate-limit/overload backoff waits
                                 latency_s=sum(a["latency_s"] for a in attempts),
                                 response_cache_hit=False, skipped=prepared.skipped,
                                 prepared=prepared, attempts=attempts)


def _cache_key(tier: Tier, user_msg: str) -> str:
    h = hashlib.sha256()
    for part in (PROMPT_VERSION, tier.model, tier.effort, SYSTEM_PROMPT, user_msg):
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()


def _record(o: ReviewOutcome, source: str, title: str) -> dict:
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "title": title[:200],
        "tier": o.tier.name,
        "model": o.tier.model,
        "effort": o.tier.effort,
        "route_reason": o.route_reason,
        "diff_est_tokens": o.prepared.est_tokens,
        "changed_lines": o.prepared.changed_lines,
        "latency_s": round(o.latency_s, 4),
        "cost_usd": o.cost_usd,
        "input_tokens": o.usage.input_tokens,
        "output_tokens": o.usage.output_tokens,
        "cache_read_input_tokens": o.usage.cache_read_input_tokens,
        "cache_creation_input_tokens": o.usage.cache_creation_input_tokens,
        "response_cache_hit": o.response_cache_hit,
        "verdict": o.review.verdict,
        "n_comments": len(o.review.comments),
        "attempts": o.attempts,
    }


def format_markdown(o: ReviewOutcome, unplaced: list[Comment] | None = None) -> str:
    """Review body posted to GitHub (and printed by the CLI)."""
    icon = {"approve": "✅", "comment": "💬", "request_changes": "⚠️"}[o.review.verdict]
    lines = [f"### {icon} Automated review: `{o.review.verdict}`", "", o.review.summary, ""]
    if unplaced:
        lines.append("**Comments outside the diff:**")
        for c in unplaced:
            lines.append(f"- `{c.file}:{c.line}` **{c.severity}/{c.category}**: {c.message}")
        lines.append("")
    if o.skipped:
        lines.append("<details><summary>Files not reviewed</summary>\n")
        lines += [f"- `{p}`: {r}" for p, r in o.skipped]
        lines.append("\n</details>\n")
    cache = "response cache hit" if o.response_cache_hit else (
        f"{o.usage.cache_read_input_tokens} prompt-cached tokens")
    lines.append(f"<sub>{o.tier.model} (effort {o.tier.effort}) · {o.route_reason} · "
                 f"{o.latency_s:.1f}s · ${o.cost_usd:.4f} · {cache}</sub>")
    return "\n".join(lines)


def comment_markdown(c: Comment) -> str:
    s = f"**{c.severity} · {c.category}**: {c.message}"
    if c.suggestion.strip():
        # Plain code block, not ```suggestion: the model's fix isn't guaranteed to be an exact
        # replacement for the commented line, and a wrong one-click suggestion is worse than none.
        s += f"\n\nSuggested fix:\n```\n{c.suggestion.strip()}\n```"
    return s


def dump(o: ReviewOutcome) -> str:
    return json.dumps(o.review.model_dump(), indent=2)
