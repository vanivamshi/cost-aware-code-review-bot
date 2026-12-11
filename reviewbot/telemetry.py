"""Step 02: log tokens, latency and cost for every review with Langfuse.

Tracing is best-effort: if Langfuse isn't configured or its API differs, reviews still run.
"""

from __future__ import annotations

import contextlib
import logging
import os

log = logging.getLogger(__name__)


class Tracer:
    def __init__(self) -> None:
        self.client = None
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            try:
                from langfuse import get_client

                self.client = get_client()
            except Exception as e:
                log.warning("Langfuse disabled: %s", e)

    @contextlib.contextmanager
    def review_trace(self, name: str, input: dict, metadata: dict):
        """Root span for one PR review. Yields a handle with `.generation(...)` and `.end(...)`."""
        if not self.client:
            yield _NullSpan()
            return
        try:
            cm = _start(self.client, "span", name=name, input=input, metadata=metadata)
            span = cm.__enter__()
        except Exception as e:
            log.warning("Langfuse trace failed to start: %s", e)
            yield _NullSpan()
            return
        handle = _Span(self.client, span)
        try:
            yield handle
        finally:
            with contextlib.suppress(Exception):
                cm.__exit__(None, None, None)

    def flush(self) -> None:
        if self.client:
            with contextlib.suppress(Exception):
                self.client.flush()


def _start(client, as_type: str, **kw):
    # Langfuse v3 exposes start_as_current_observation(as_type=...); early v3 releases
    # used start_as_current_span / start_as_current_generation.
    if hasattr(client, "start_as_current_observation"):
        return client.start_as_current_observation(as_type=as_type, **kw)
    return getattr(client, f"start_as_current_{as_type}")(**kw)


class _NullSpan:
    def generation(self, **kw):  # noqa: D401
        pass

    def end(self, **kw):
        pass


class _Span:
    def __init__(self, client, span):
        self.client, self.span = client, span

    def generation(self, *, name, model, input, output, usage, cost_usd, latency_s, metadata):
        try:
            with _start(self.client, "generation", name=name, model=model, input=input,
                        metadata={**metadata, "latency_s": latency_s}) as gen:
                gen.update(
                    output=output,
                    usage_details={
                        "input": usage.input_tokens,
                        "output": usage.output_tokens,
                        "cache_read_input_tokens": usage.cache_read_input_tokens,
                        "cache_creation_input_tokens": usage.cache_creation_input_tokens,
                    },
                    cost_details={"total": cost_usd},
                )
        except Exception as e:
            log.warning("Langfuse generation log failed: %s", e)

    def end(self, *, output, metadata):
        with contextlib.suppress(Exception):
            self.span.update(output=output, metadata=metadata)
