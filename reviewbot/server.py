"""Webhook server: reviews PRs on `pull_request` events and serves /metrics for Prometheus."""

from __future__ import annotations

import hashlib
import hmac
import logging

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import CollectorRegistry, generate_latest

from .config import RoutingConfig, Settings
from .github import GitHub
from .metrics import ReviewCollector
from .reviewer import Reviewer
from .service import review_pr
from .store import Store

log = logging.getLogger("reviewbot.server")


def create_app() -> FastAPI:
    settings = Settings()
    store = Store(settings.redis_url, settings.data_dir, settings.cache_ttl)
    reviewer = Reviewer(store, RoutingConfig.load())
    gh = GitHub(settings.github_token)
    registry = CollectorRegistry()
    registry.register(ReviewCollector(store))
    app = FastAPI(title="cost-aware-review-bot")

    def run_review(owner: str, repo: str, number: int) -> None:
        try:
            pr = gh.get_pr(owner, repo, number)
            outcome, _, url = review_pr(gh, reviewer, pr, post=True, source="webhook")
            log.info("Reviewed %s with %s in %.1fs for $%.4f -> %s", pr.slug, outcome.tier.label(),
                     outcome.latency_s, outcome.cost_usd, url)
        except Exception:
            log.exception("Review of %s/%s#%s failed", owner, repo, number)
        finally:
            reviewer.tracer.flush()

    @app.post("/webhook")
    async def webhook(request: Request, background: BackgroundTasks,
                      x_github_event: str = Header(""), x_hub_signature_256: str = Header("")):
        raw = await request.body()
        if not settings.webhook_secret:
            raise HTTPException(500, "GITHUB_WEBHOOK_SECRET is not set")
        expected = "sha256=" + hmac.new(settings.webhook_secret.encode(), raw, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, x_hub_signature_256):
            raise HTTPException(401, "bad signature")
        if x_github_event != "pull_request":
            return {"ignored": x_github_event}
        event = await request.json()
        pr = event.get("pull_request", {})
        if event.get("action") not in {"opened", "synchronize", "reopened", "ready_for_review"} or pr.get("draft"):
            return {"ignored": event.get("action")}
        repo = event["repository"]
        background.add_task(run_review, repo["owner"]["login"], repo["name"], pr["number"])
        return {"queued": f"{repo['full_name']}#{pr['number']}"}

    @app.get("/metrics")
    def metrics():
        return PlainTextResponse(generate_latest(registry), media_type="text/plain; version=0.0.4")

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "redis": store.redis is not None}

    return app
