"""Model providers behind one interface: Claude (Anthropic SDK) and Gemini (google-genai).

A tier's model name picks the provider: `gemini-*` -> Gemini, everything else -> Claude.
Each provider returns an LLMResponse with usage normalized to reviewbot.pricing.Usage, so cost,
latency, Langfuse and metrics code is provider-agnostic.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from .config import SERVER_FALLBACK_MODELS, Tier
from .pricing import Usage


@dataclass
class LLMResponse:
    text: str
    stop_reason: str          # end_turn | max_tokens | refusal | other:<raw>
    usage: Usage
    model: str
    latency_s: float
    request_id: str | None = None
    refusal_category: str | None = None


class RateLimited(RuntimeError):
    """Quota/rate limit that retrying soon won't fix (e.g. a daily free-tier cap)."""


class Unavailable(RuntimeError):
    """Provider overloaded / 5xx after retries. Infrastructure, not a quality failure."""


def provider_for(model: str) -> str:
    return "gemini" if model.startswith("gemini-") else "anthropic"


# ---------------------------------------------------------------------------------- Claude
class ClaudeProvider:
    def __init__(self, client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    def generate(self, tier: Tier, system: str, user: str, schema: dict) -> LLMResponse:
        kwargs = dict(
            model=tier.model,
            max_tokens=tier.max_output_tokens,
            # Frozen system prompt marked as a cache breakpoint (Step 04).
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": tier.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        t0 = time.perf_counter()
        if tier.model in SERVER_FALLBACK_MODELS:
            # On a safety-classifier decline, the API reruns the request on a fallback model.
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        latency = time.perf_counter() - t0
        stop = resp.stop_reason if resp.stop_reason in ("end_turn", "max_tokens", "refusal") \
            else f"other:{resp.stop_reason}"
        details = getattr(resp, "stop_details", None)
        return LLMResponse(
            text="".join(b.text for b in resp.content if b.type == "text"),
            stop_reason=stop, usage=Usage.from_api(resp.usage), model=resp.model,
            latency_s=latency, request_id=getattr(resp, "_request_id", None),
            refusal_category=getattr(details, "category", None))


# ---------------------------------------------------------------------------------- Gemini
_GEMINI_REFUSALS = {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION"}
# Gemini 2.5 takes a thinking token budget; Gemini 3+ takes a thinking level.
_BUDGET_25 = {"low": 0, "medium": 2048, "high": 8192, "xhigh": 16384, "max": 24576}


class GeminiProvider:
    def __init__(self, client=None):
        if client is None:
            from google import genai

            key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            client = genai.Client(api_key=key)
        self.client = client

    def _thinking(self, model: str, effort: str):
        from google.genai import types

        if model.startswith("gemini-2.5"):
            budget = _BUDGET_25.get(effort, 2048)
            if "pro" in model:
                budget = max(budget, 128)  # 2.5 Pro can't turn thinking off
            return types.ThinkingConfig(thinking_budget=budget)
        return types.ThinkingConfig(thinking_level=effort.upper() if effort != "max" else "XHIGH")

    def _call_with_backoff(self, model: str, user: str, config, attempts: int = 4):
        """Per-minute 429s: wait the server's retryDelay (if short) and retry.
        Per-day quota 429s: raise RateLimited immediately. Latency excludes the waits."""
        import re

        from google.genai import errors

        for i in range(attempts):
            t0 = time.perf_counter()
            try:
                resp = self.client.models.generate_content(model=model, contents=user, config=config)
                return resp, time.perf_counter() - t0
            except errors.ServerError as e:  # 500/503 "high demand": back off 5s, 15s, 45s
                if i == attempts - 1:
                    raise Unavailable(f"{model}: {str(e)[:120]}") from e
                time.sleep(5 * 3 ** i)
                continue
            except errors.ClientError as e:
                if e.code != 429:
                    raise
                msg = str(e)
                m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"'retryDelay': '(\d+)s'", msg)
                delay = float(m.group(1)) if m else 30.0
                if "PerDay" in msg or delay > 90 or i == attempts - 1:
                    raise RateLimited(f"{model}: quota exhausted ({msg[:160]}...)") from e
                time.sleep(delay + 1)
        raise RateLimited(model)

    def generate(self, tier: Tier, system: str, user: str, schema: dict) -> LLMResponse:
        from google.genai import types

        config = types.GenerateContentConfig(
            # Static system instruction first = stable prefix for Gemini's implicit caching.
            system_instruction=system,
            max_output_tokens=tier.max_output_tokens,  # includes thinking tokens on Gemini
            response_mime_type="application/json",
            response_json_schema=schema,
            thinking_config=self._thinking(tier.model, tier.effort),
        )
        resp, latency = self._call_with_backoff(tier.model, user, config)

        um = resp.usage_metadata
        prompt = (um.prompt_token_count or 0) if um else 0
        cached = (um.cached_content_token_count or 0) if um else 0
        out = ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0
        usage = Usage(input_tokens=prompt - cached, output_tokens=out, cache_read_input_tokens=cached)

        stop, category = "end_turn", None
        fb = getattr(resp, "prompt_feedback", None)
        cand = resp.candidates[0] if resp.candidates else None
        if fb is not None and getattr(fb, "block_reason", None):
            stop, category = "refusal", str(fb.block_reason)
        elif cand is None:
            stop = "other:no_candidates"
        else:
            reason = cand.finish_reason.name if cand.finish_reason else "STOP"
            if reason == "MAX_TOKENS":
                stop = "max_tokens"
            elif reason in _GEMINI_REFUSALS:
                stop, category = "refusal", reason
            elif reason != "STOP":
                stop = f"other:{reason}"
        text = ""
        if cand is not None and cand.content and cand.content.parts:
            text = "".join(p.text for p in cand.content.parts if p.text and not getattr(p, "thought", False))
        return LLMResponse(text=text, stop_reason=stop, usage=usage,
                           model=getattr(resp, "model_version", None) or tier.model,
                           latency_s=latency, request_id=getattr(resp, "response_id", None),
                           refusal_category=category)


class Providers:
    """Lazily builds one client per provider so a router can mix Claude and Gemini tiers."""

    def __init__(self, anthropic_client=None, gemini_client=None):
        self._clients = {"anthropic": anthropic_client, "gemini": gemini_client}
        self._providers: dict[str, object] = {}

    def get(self, model: str):
        name = provider_for(model)
        if name not in self._providers:
            cls = GeminiProvider if name == "gemini" else ClaudeProvider
            self._providers[name] = cls(self._clients[name])
        return self._providers[name]

    def generate(self, tier: Tier, system: str, user: str, schema: dict) -> LLMResponse:
        return self.get(tier.model).generate(tier, system, user, schema)
