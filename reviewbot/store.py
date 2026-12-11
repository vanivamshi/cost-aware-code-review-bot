"""Redis-backed response cache + per-review metrics log.

Every review is appended to `data/reviews.jsonl` (always) and to a capped Redis list (when Redis
is reachable). p95 latency / cost-per-review are computed from those records.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Iterable

log = logging.getLogger(__name__)

REVIEWS_KEY = "reviewbot:reviews"
CACHE_PREFIX = "reviewbot:cache:"
MAX_RECORDS = 20_000


class Store:
    def __init__(self, redis_url: str | None, data_dir: Path, cache_ttl: int = 7 * 86400):
        self.cache_ttl = cache_ttl
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.data_dir / "reviews.jsonl"
        self.redis = None
        if redis_url:
            try:
                import redis

                r = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=2)
                r.ping()
                self.redis = r
            except Exception as e:  # Redis is optional
                log.warning("Redis unavailable (%s); using %s only, no response cache", e, self.jsonl)

    # ---- response cache -------------------------------------------------------------------
    def cache_get(self, key: str) -> dict | None:
        if not self.redis:
            return None
        raw = self.redis.get(CACHE_PREFIX + key)
        return json.loads(raw) if raw else None

    def cache_set(self, key: str, value: dict) -> None:
        if self.redis:
            self.redis.set(CACHE_PREFIX + key, json.dumps(value), ex=self.cache_ttl)

    # ---- metrics records ------------------------------------------------------------------
    def record(self, rec: dict) -> None:
        line = json.dumps(rec, sort_keys=True)
        with self.jsonl.open("a") as f:
            f.write(line + "\n")
        if self.redis:
            pipe = self.redis.pipeline()
            pipe.lpush(REVIEWS_KEY, line)
            pipe.ltrim(REVIEWS_KEY, 0, MAX_RECORDS - 1)
            pipe.execute()

    def records(self) -> list[dict]:
        if self.redis:
            return [json.loads(x) for x in self.redis.lrange(REVIEWS_KEY, 0, -1)][::-1]
        if not self.jsonl.exists():
            return []
        return [json.loads(l) for l in self.jsonl.read_text().splitlines() if l.strip()]


def percentile(values: Iterable[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100)."""
    xs = sorted(values)
    if not xs:
        return float("nan")
    k = max(0, math.ceil(p / 100 * len(xs)) - 1)
    return xs[k]


def summarize(records: list[dict]) -> dict[str, dict]:
    """Per-model and overall: count, p50/p95 latency, avg/p95/total cost, cache hit rate."""
    groups: dict[str, list[dict]] = {"ALL": records}
    for r in records:
        groups.setdefault(r["model"], []).append(r)
    out = {}
    for name, rs in groups.items():
        if not rs:
            continue
        lat = [r["latency_s"] for r in rs]
        cost = [r["cost_usd"] for r in rs]
        prompt = sum(r.get("input_tokens", 0) + r.get("cache_read_input_tokens", 0)
                     + r.get("cache_creation_input_tokens", 0) for r in rs)
        out[name] = {
            "reviews": len(rs),
            "p50_latency_s": percentile(lat, 50),
            "p95_latency_s": percentile(lat, 95),
            "avg_cost_usd": sum(cost) / len(cost),
            "p95_cost_usd": percentile(cost, 95),
            "total_cost_usd": sum(cost),
            "response_cache_hit_rate": sum(1 for r in rs if r.get("response_cache_hit")) / len(rs),
            "prompt_cache_read_ratio": (sum(r.get("cache_read_input_tokens", 0) for r in rs) / prompt)
            if prompt else 0.0,
        }
    return out
