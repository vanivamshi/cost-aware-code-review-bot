"""Prometheus exporter for Grafana (Step 04). Metrics are computed at scrape time from the review
records in Redis, so reviews run from the CLI, the webhook server or the eval all show up."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.registry import Collector

from .store import Store, summarize


class ReviewCollector(Collector):
    def __init__(self, store: Store, window_hours: int = 24):
        self.store = store
        self.window = timedelta(hours=window_hours)

    def collect(self):
        records = [r for r in self.store.records() if r.get("source") != "eval"]
        cutoff = datetime.now(timezone.utc) - self.window
        recent = [r for r in records if datetime.fromisoformat(r["ts"]) >= cutoff]

        totals = CounterMetricFamily("reviewbot_reviews", "Reviews performed", labels=["model"])
        cost_total = CounterMetricFamily("reviewbot_cost_usd", "Total spend", labels=["model"])
        for model, s in summarize(records).items():
            if model == "ALL":
                continue
            totals.add_metric([model], s["reviews"])
            cost_total.add_metric([model], s["total_cost_usd"])
        yield totals
        yield cost_total

        h = int(self.window.total_seconds() // 3600)
        lat = GaugeMetricFamily("reviewbot_latency_seconds", f"Review latency over last {h}h",
                                labels=["model", "quantile"])
        cpr = GaugeMetricFamily("reviewbot_cost_per_review_usd", f"Cost per review over last {h}h",
                                labels=["model", "stat"])
        hit = GaugeMetricFamily("reviewbot_cache_ratio", f"Cache effectiveness over last {h}h",
                                labels=["model", "kind"])
        for model, s in summarize(recent).items():
            lat.add_metric([model, "0.5"], s["p50_latency_s"])
            lat.add_metric([model, "0.95"], s["p95_latency_s"])
            cpr.add_metric([model, "avg"], s["avg_cost_usd"])
            cpr.add_metric([model, "p95"], s["p95_cost_usd"])
            hit.add_metric([model, "response"], s["response_cache_hit_rate"])
            hit.add_metric([model, "prompt_read"], s["prompt_cache_read_ratio"])
        yield lat
        yield cpr
        yield hit
