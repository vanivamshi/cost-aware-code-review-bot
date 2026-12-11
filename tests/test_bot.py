"""Offline tests: no network, a fake Anthropic client stands in for the API."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from reviewbot import evaluate as ev
from reviewbot.config import RoutingConfig
from reviewbot.diff import parse_diff, prepare_diff
from reviewbot.github import parse_pr_ref
from reviewbot.pricing import Usage, cost_usd
from reviewbot.reviewer import Reviewer, ReviewError
from reviewbot.router import route
from reviewbot.service import split_comments
from reviewbot.store import Store, percentile, summarize

CASES = Path(__file__).parent.parent / "eval" / "cases"


def _case(cid):
    return next(c for c in ev.load_cases(CASES) if c.id == cid)


# ---------------------------------------------------------------- fake client
class FakeMessages:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def create(self, **kw):
        self.calls.append(kw)
        stop, text = self.replies.pop(0)
        return SimpleNamespace(
            model=kw["model"], stop_reason=stop, stop_details=None, _request_id="req_test",
            content=[SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200,
                                  cache_creation_input_tokens=0, cache_read_input_tokens=800))


class FakeClient:
    def __init__(self, replies):
        self.messages = FakeMessages(replies)
        self.beta = SimpleNamespace(messages=self.messages)


REVIEW = json.dumps({"summary": "Adds search.", "verdict": "request_changes", "comments": [
    {"file": "app/users.py", "line": 14, "severity": "critical", "category": "security",
     "message": "SQL injection", "suggestion": "use ? params"},
    {"file": "app/users.py", "line": 999, "severity": "minor", "category": "bug",
     "message": "outside diff", "suggestion": ""}]})


@pytest.fixture
def store(tmp_path):
    return Store(None, tmp_path)


@pytest.fixture(autouse=True)
def anthropic_default(monkeypatch):
    # Tests below assume Claude default tiers unless they opt into Gemini.
    monkeypatch.setenv("REVIEWBOT_PROVIDER", "anthropic")


class FakeGemini:
    def __init__(self, finish="STOP", text=None):
        self.calls, self.finish, self.text = [], finish, text or REVIEW
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        part = SimpleNamespace(text=self.text, thought=False)
        return SimpleNamespace(
            model_version=model + "-001", response_id="resp_1", prompt_feedback=None,
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=self.finish),
                                        content=SimpleNamespace(parts=[part]))],
            usage_metadata=SimpleNamespace(prompt_token_count=3000, cached_content_token_count=2048,
                                           candidates_token_count=300, thoughts_token_count=100))


def test_gemini_provider_routing_and_cost(store, monkeypatch):
    monkeypatch.setenv("REVIEWBOT_PROVIDER", "gemini")
    fake = FakeGemini()
    r = Reviewer(store, RoutingConfig(), gemini_client=fake)
    case = _case("s1_sql_injection")
    o = r.review(title=case.title, body="", diff_text=case.diff)
    call = fake.calls[0]
    assert call["model"] == "gemini-2.5-flash-lite"
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].thinking_config.thinking_budget == 0  # effort low on 2.5
    assert o.usage.cache_read_input_tokens == 2048 and o.usage.input_tokens == 952
    assert o.usage.output_tokens == 400  # thinking tokens billed as output
    # 952*0.10 + 2048*0.01 + 400*0.40 per 1M
    assert o.cost_usd == pytest.approx((952 * 0.10 + 2048 * 0.01 + 400 * 0.40) / 1e6)
    big = _case("l1_resource_leak")
    r.review(title=big.title, body="", diff_text=big.diff)
    assert fake.calls[1]["model"] == "gemini-4-carbon"
    assert fake.calls[1]["config"].thinking_config.thinking_level.name == "LOW"


def test_gemini_safety_is_refusal(store, monkeypatch):
    monkeypatch.setenv("REVIEWBOT_PROVIDER", "gemini")
    r = Reviewer(store, RoutingConfig(), gemini_client=FakeGemini(finish="SAFETY", text=""))
    case = _case("s1_sql_injection")
    with pytest.raises(ReviewError, match="SAFETY"):
        r.review(title=case.title, body="", diff_text=case.diff)


# ---------------------------------------------------------------- tests
def test_parse_pr_ref():
    assert parse_pr_ref("https://github.com/psf/requests/pull/6710") == ("psf", "requests", 6710)
    assert parse_pr_ref("psf/requests#12") == ("psf", "requests", 12)
    with pytest.raises(ValueError):
        parse_pr_ref("nope")


def test_parse_diff_lines():
    f = parse_diff(_case("s1_sql_injection").diff)[0]
    assert f.path == "app/users.py" and f.added == 6 and f.removed == 0
    assert 14 in f.commentable_lines and 1 in f.commentable_lines


def test_prepare_diff_ignores_and_budgets():
    lock = "diff --git a/poetry.lock b/poetry.lock\n--- a/poetry.lock\n+++ b/poetry.lock\n@@ -1 +1 @@\n-a\n+b\n"
    p = prepare_diff(lock + _case("l1_resource_leak").diff, max_tokens=600)
    reasons = dict(p.skipped)
    assert "ignored" in reasons["poetry.lock"]
    assert any("over token budget" in r for r in reasons.values())
    assert p.est_tokens <= 600


def test_case_buckets_cover_all_tiers():
    cfg = RoutingConfig()
    buckets = {c.id: ev.bucket_of(c, cfg) for c in ev.load_cases(CASES)}
    assert set(buckets.values()) == {"small", "medium", "large"}
    assert buckets["s1_sql_injection"] == "small"
    assert buckets["m1_race_counter"] == "medium"
    assert buckets["l1_resource_leak"] == "large"


def test_risky_path_bumps_tier():
    diff = _case("s1_sql_injection").diff.replace("app/users.py", "app/auth/users.py")
    d = route(prepare_diff(diff, 60_000), RoutingConfig())
    assert d.tier.name == "medium" and "risky" in d.reason


def test_cost_math():
    u = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost_usd("claude-opus-5-5", u) == pytest.approx(24.0)
    assert cost_usd("claude-haiku-5-5", Usage(cache_read_input_tokens=1_000_000)) == pytest.approx(0.01)
    # Haiku long-context rate above 100K prompt tokens
    assert cost_usd("claude-haiku-5-5", Usage(input_tokens=200_000)) == pytest.approx(0.10)


def test_percentile():
    assert percentile(range(1, 101), 95) == 95
    assert percentile([3.0], 95) == 3.0


def test_review_routes_caches_and_records(store):
    client = FakeClient([("end_turn", REVIEW)])
    r = Reviewer(store, RoutingConfig(), client=client)
    case = _case("s1_sql_injection")
    o = r.review(title=case.title, body="", diff_text=case.diff)
    call = client.messages.calls[0]
    assert call["model"] == "claude-haiku-5-5"  # small diff -> small model
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert "betas" not in call  # haiku: no server-side fallback
    assert o.review.verdict == "request_changes" and o.cost_usd > 0
    placed, unplaced = split_comments(o)
    assert [c.line for c in placed] == [14] and [c.line for c in unplaced] == [999]
    rec = store.records()[0]
    assert rec["model"] == "claude-haiku-5-5" and rec["cache_read_input_tokens"] == 800


def test_large_tier_uses_fallbacks(store):
    client = FakeClient([("end_turn", REVIEW)])
    r = Reviewer(store, RoutingConfig(), client=client)
    case = _case("l1_resource_leak")
    r.review(title=case.title, body="", diff_text=case.diff)
    call = client.messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]


def test_max_tokens_escalates(store):
    client = FakeClient([("max_tokens", '{"summary": "trunc'), ("end_turn", REVIEW)])
    r = Reviewer(store, RoutingConfig(), client=client)
    case = _case("s1_sql_injection")
    o = r.review(title=case.title, body="", diff_text=case.diff)
    assert [c["model"] for c in client.messages.calls] == ["claude-haiku-5-5", "claude-sonnet-5-5"]
    assert o.tier.name == "medium" and len(o.attempts) == 2 and "escalated" in o.route_reason


def test_refusal_raises(store):
    r = Reviewer(store, RoutingConfig(), client=FakeClient([("refusal", "")]))
    case = _case("s1_sql_injection")
    with pytest.raises(ReviewError):
        r.review(title=case.title, body="", diff_text=case.diff)


def test_summarize_and_shipping_choice():
    recs = [{"model": "m", "latency_s": i, "cost_usd": 0.01, "response_cache_hit": i == 1}
            for i in range(1, 21)]
    s = summarize(recs)["m"]
    assert s["p95_latency_s"] == 19 and s["response_cache_hit_rate"] == 0.05

    rows = []
    for model, cost, passed in [("claude-haiku-5-5", 0.001, False), ("claude-sonnet-5-5", 0.01, True),
                                ("claude-opus-5-5", 0.03, True)]:
        rows.append({"case": "x", "bucket": "small", "model": model, "effort": "low",
                     "passed": passed, "cost_usd": cost, "latency_s": 1.0})
    cfg, decisions = ev.choose_shipping(rows, RoutingConfig(), threshold=0.85)
    assert cfg.tiers["small"].model == "claude-sonnet-5-5"
    assert "kept" in decisions["large"]  # no large cases -> unchanged
    assert ev.routed_point(rows, cfg)["pass_rate"] == 1.0


def test_routing_config_roundtrip(tmp_path):
    cfg = RoutingConfig()
    cfg.tiers["small"].effort = "medium"
    cfg.save(tmp_path / "r.json")
    assert RoutingConfig.load(tmp_path / "r.json").tiers["small"].effort == "medium"
