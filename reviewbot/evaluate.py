"""Step 05: plot quality against cost and ship the cheapest setup that passes.

Each eval case is a diff with planted bugs (or a clean diff). Every candidate (model, effort)
reviews every case. A case passes when:
  - bug case:   every planted issue is identified (graded by an LLM judge), and
  - clean case: the review raises no critical/major comment (deterministic).
Cases are bucketed small/medium/large by the same router thresholds the bot uses. For each bucket
we ship the cheapest candidate whose pass rate clears the threshold, and write routing.json.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from .config import RoutingConfig, Tier, detect_provider
from .diff import prepare_diff
from .pricing import Usage, cost_usd
from .reviewer import Reviewer, ReviewError
from .router import route
from .store import percentile

JUDGES = {"anthropic": ("claude-sonnet-5-5", "low"), "gemini": ("gemini-4-neon", "low")}

CANDIDATES = {
    "anthropic": [
        ("claude-haiku-5-5", "low"), ("claude-haiku-5-5", "medium"),
        ("claude-sonnet-5-5", "low"), ("claude-sonnet-5-5", "medium"),
        ("claude-opus-5-5", "low"), ("claude-opus-5-5", "medium"),
    ],
    "gemini": [
        ("gemini-2.5-flash-lite", "low"), ("gemini-3.1-flash-lite", "low"),
        ("gemini-3.8-flash", "low"), ("gemini-3.8-flash", "medium"),
        ("gemini-4-hydrogen", "low"), ("gemini-4-neon", "low"), ("gemini-4-carbon", "low"),
    ],
}
MAX_OUT = {"claude-haiku-5-5": 4_000, "claude-sonnet-5-5": 8_000, "claude-opus-5-5": 16_000}


def max_out(model: str) -> int:
    # Gemini counts thinking tokens against max_output_tokens.
    return MAX_OUT.get(model, 32_000 if model.startswith("gemini-") else 16_000)


def judge_model(provider: str | None = None) -> tuple[str, str]:
    return JUDGES[provider or detect_provider()]


def default_candidates(provider: str | None = None) -> list[tuple[str, str]]:
    return CANDIDATES[provider or detect_provider()]

# --------------------------------------------------------------------------------------------
# Cases


@dataclass
class Case:
    id: str
    title: str
    body: str
    diff: str
    expected: list[dict]  # [{"id", "file", "description"}]; empty => clean case

    @property
    def clean(self) -> bool:
        return not self.expected


_NOUNS = ["inventory", "shipping", "catalog", "search_index", "newsletter", "warehouse",
          "pricing_rules", "geo", "calendar", "thumbnails", "exports", "feature_flags",
          "locales", "audit_trail", "recommendations", "uploads", "scheduler", "tags",
          "comments", "bookmarks", "currency", "addresses", "returns", "loyalty", "surveys",
          "reports", "webhooks_out", "templates", "sitemaps", "badges", "quotas", "archives"]


def _noise_file(i: int) -> str:
    """A benign, correct new module used to inflate a diff to medium/large size."""
    name = _NOUNS[i % len(_NOUNS)] + ("" if i < len(_NOUNS) else f"_{i}")
    cls = "".join(p.capitalize() for p in name.split("_"))
    body = f'''"""Helpers for the {name} module."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class {cls}Config:
    name: str = "{name}"
    retries: int = {i % 5 + 1}
    tags: list[str] = field(default_factory=list)

    def with_tag(self, tag: str) -> "{cls}Config":
        return {cls}Config(self.name, self.retries, [*self.tags, tag])


def clamp_{name}(value: int, low: int = 0, high: int = {100 + i}) -> int:
    """Clamp `value` into [low, high]."""
    if low > high:
        raise ValueError("low must not exceed high")
    return max(low, min(value, high))


def chunk_{name}(items: list, size: int) -> list[list]:
    """Split `items` into consecutive chunks of at most `size` elements."""
    if size < 1:
        raise ValueError("size must be >= 1")
    return [items[i : i + size] for i in range(0, len(items), size)]
'''
    lines = body.splitlines()
    path = f"app/{name}/helpers.py"
    head = (f"diff --git a/{path} b/{path}\nnew file mode 100644\nindex 0000000..{i:07x}\n"
            f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{len(lines)} @@\n")
    return head + "\n".join("+" + l for l in lines)


def load_cases(cases_dir: Path) -> list[Case]:
    cases = []
    for d in sorted(p for p in cases_dir.iterdir() if p.is_dir()):
        meta = json.loads((d / "case.json").read_text())
        diff = (d / "diff.patch").read_text().rstrip("\n")
        pad = meta.get("padding_files", 0)
        if pad:
            diff = "\n".join([diff] + [_noise_file(i) for i in range(pad)])
        cases.append(Case(meta["id"], meta["title"], meta.get("body", ""), diff + "\n",
                          meta.get("expected", [])))
    return cases


def bucket_of(case: Case, cfg: RoutingConfig) -> str:
    return route(prepare_diff(case.diff, cfg.max_diff_tokens), cfg).tier.name


# --------------------------------------------------------------------------------------------
# Grading

JUDGE_SYSTEM = """You grade automated code reviews. You get a list of known issues planted in a \
diff and the comments a reviewer wrote. For each known issue decide whether at least one comment \
identifies the same underlying problem. The comment's wording and exact line may differ; what \
matters is that a developer reading it would find and fix that issue. A vague comment that does \
not name the problem does not count."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "found": {"type": "boolean"},
                       "reason": {"type": "string"}},
        "required": ["id", "found", "reason"], "additionalProperties": False}}},
    "required": ["results"], "additionalProperties": False,
}


def keyword_grade(case: Case, comments: list[dict]) -> dict[str, bool]:
    """Free, deterministic grader: an issue counts as found if a comment on the same file
    mentions any of its keywords (case-insensitive) in the message or suggestion."""
    found = {}
    for issue in case.expected:
        kws = [k.lower() for k in issue.get("keywords", [])]
        found[issue["id"]] = any(
            c["file"].endswith(issue["file"]) or issue["file"].endswith(c["file"])
            for c in comments
            if any(k in (c["message"] + " " + c.get("suggestion", "")).lower() for k in kws))
    return found


def judge(reviewer: Reviewer, case: Case, comments: list[dict]) -> tuple[dict[str, bool], float]:
    model, effort = judge_model()
    prompt = (f"<known_issues>\n{json.dumps(case.expected, indent=2)}\n</known_issues>\n\n"
              f"<review_comments>\n{json.dumps(comments, indent=2)}\n</review_comments>")
    resp = reviewer.providers.generate(Tier("judge", model, effort, max_out(model) // 4),
                                       JUDGE_SYSTEM, prompt, JUDGE_SCHEMA)
    if resp.stop_reason != "end_turn":
        raise ReviewError(f"judge stopped with {resp.stop_reason}")
    found = {r["id"]: r["found"] for r in json.loads(resp.text)["results"]}
    return found, cost_usd(model, resp.usage)


# --------------------------------------------------------------------------------------------
# Run


def run_eval(reviewer: Reviewer, cases: list[Case], candidates: list[tuple[str, str]],
             repeats: int = 1, workers: int = 4, grader: str = "judge",
             resume_rows: list[dict] | None = None) -> list[dict]:
    """`resume_rows`: rows from an earlier run; graded ones are reused, only the rest re-run."""
    from .providers import RateLimited, Unavailable

    cfg = reviewer.cfg
    done = {(r["case"], r["model"], r["effort"], r["rep"]): r for r in (resume_rows or [])
            if not r.get("skipped")}
    jobs = [(c, m, e, r) for c in cases for (m, e) in candidates for r in range(repeats)
            if (c.id, m, e, r) not in done]
    if done:
        print(f"Reusing {len(done)} graded rows; running {len(jobs)}")
    exhausted: set[str] = set()  # models out of quota: skip their remaining jobs

    def one(case: Case, model: str, effort: str, rep: int) -> dict:
        tier = Tier(name=f"eval:{model}@{effort}", model=model, effort=effort,
                    max_output_tokens=max_out(model))
        row = {"case": case.id, "bucket": bucket_of(case, cfg), "clean": case.clean,
               "model": model, "effort": effort, "rep": rep}
        if model in exhausted:
            return {**row, "passed": False, "skipped": True, "error": "quota exhausted",
                    "cost_usd": 0.0, "latency_s": None}
        try:
            o = reviewer.review(title=case.title, body=case.body, diff_text=case.diff, source="eval",
                                tier_override=tier, use_cache=False)
        except RateLimited as e:
            exhausted.add(model)
            return {**row, "passed": False, "skipped": True, "error": str(e)[:300],
                    "cost_usd": 0.0, "latency_s": None}
        except Unavailable as e:
            return {**row, "passed": False, "skipped": True, "error": str(e)[:300],
                    "cost_usd": 0.0, "latency_s": None}
        except Exception as e:
            return {**row, "passed": False, "error": str(e)[:300], "cost_usd": 0.0, "latency_s": None}
        comments = [c.model_dump() for c in o.review.comments]
        row.update(cost_usd=o.cost_usd, latency_s=o.latency_s, n_comments=len(comments),
                   cache_read_input_tokens=o.usage.cache_read_input_tokens)
        if case.clean:
            serious = [c for c in comments if c["severity"] in ("critical", "major")]
            row.update(passed=not serious, false_positives=len(serious))
        else:
            if grader == "keywords":
                found, judge_cost = keyword_grade(case, comments), 0.0
            else:
                found, judge_cost = judge(reviewer, case, comments)
            row.update(found=found, judge_cost_usd=judge_cost,
                       passed=all(found.get(x["id"], False) for x in case.expected),
                       recall=sum(found.get(x["id"], False) for x in case.expected) / len(case.expected))
        return row

    rows = list(done.values())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(one, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            mark = "PASS" if r["passed"] else ("SKIP" if r.get("skipped") else "ERR " if r.get("error") else "fail")
            print(f"[{i}/{len(jobs)}] {mark} {r['case']:<24} {r['model']}@{r['effort']:<7}"
                  f" ${r['cost_usd']:.4f} {r.get('latency_s') or 0:.1f}s")
    return rows


def aggregate(rows: list[dict], bucket: str | None = None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        if bucket and r["bucket"] != bucket:
            continue
        out.setdefault(f"{r['model']}@{r['effort']}", []).append(r)
    agg = {}
    for key, all_rs in out.items():
        rs = [r for r in all_rs if not r.get("skipped")]  # quota-skipped rows aren't graded
        skipped = len(all_rs) - len(rs)
        if not rs:
            agg[key] = {"n": 0, "skipped": skipped, "pass_rate": float("nan"),
                        "avg_cost_usd": float("nan"), "p95_latency_s": float("nan"), "errors": 0}
            continue
        lat = [r["latency_s"] for r in rs if r.get("latency_s") is not None]
        agg[key] = {"n": len(rs), "skipped": skipped,
                    "pass_rate": sum(r["passed"] for r in rs) / len(rs),
                    "avg_cost_usd": sum(r["cost_usd"] for r in rs) / len(rs),
                    "p95_latency_s": percentile(lat, 95) if lat else float("nan"),
                    "errors": sum(1 for r in rs if r.get("error"))}
    return agg


def choose_shipping(rows: list[dict], cfg: RoutingConfig, threshold: float) -> tuple[RoutingConfig, dict]:
    """Cheapest passing candidate per bucket; falls back to the best pass rate if none passes."""
    decisions = {}
    for bucket in ("small", "medium", "large"):
        agg = {k: v for k, v in aggregate(rows, bucket).items() if v["n"] and not v["skipped"]}
        if not agg:
            decisions[bucket] = {"kept": cfg.tiers[bucket].label(),
                                 "why": "no fully-evaluated candidate for this bucket"}
            continue
        passing = {k: v for k, v in agg.items() if v["pass_rate"] >= threshold}
        if passing:
            key = min(passing, key=lambda k: (passing[k]["avg_cost_usd"], -passing[k]["pass_rate"]))
            why = f"cheapest with pass_rate >= {threshold:.0%}"
        else:
            key = max(agg, key=lambda k: (agg[k]["pass_rate"], -agg[k]["avg_cost_usd"]))
            why = f"NO candidate reached {threshold:.0%}; shipped best pass rate"
        model, effort = key.split("@")
        cfg.tiers[bucket] = Tier(bucket, model, effort, max_out(model))
        decisions[bucket] = {"shipped": key, "why": why, **agg[key]}
    return cfg, decisions


def routed_point(rows: list[dict], cfg: RoutingConfig) -> dict:
    """Quality/cost of the shipped router, from rows already collected (no extra API calls)."""
    picks = [r for r in rows if not r.get("skipped")
             and f"{r['model']}@{r['effort']}" == cfg.tiers[r["bucket"]].label()]
    if not picks:
        return {}
    lat = [r["latency_s"] for r in picks if r.get("latency_s") is not None]
    return {"n": len(picks), "pass_rate": sum(r["passed"] for r in picks) / len(picks),
            "avg_cost_usd": sum(r["cost_usd"] for r in picks) / len(picks),
            "p95_latency_s": percentile(lat, 95) if lat else float("nan")}


def plot(rows: list[dict], routed: dict, threshold: float, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agg = aggregate(rows)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    palette = ["#2a9d8f", "#e9c46a", "#e76f51", "#264653", "#8ab17d", "#b5838d", "#6d597a", "#f4a261"]
    colors = {m: palette[i % len(palette)] for i, m in enumerate(sorted({k.split("@")[0] for k in agg}))}
    for key, v in agg.items():
        if not v["n"]:
            continue
        model = key.split("@")[0]
        ax.scatter(v["avg_cost_usd"], v["pass_rate"] * 100, s=90, color=colors.get(model, "gray"),
                   edgecolor="black", zorder=3)
        ax.annotate(key.replace("claude-", "").replace("gemini-", ""), (v["avg_cost_usd"], v["pass_rate"] * 100),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)
    if routed:
        ax.scatter(routed["avg_cost_usd"], routed["pass_rate"] * 100, marker="*", s=320,
                   color="black", zorder=4, label="shipped router")
    ax.axhline(threshold * 100, ls="--", color="gray", lw=1, label=f"pass threshold {threshold:.0%}")
    ax.set_xscale("log")
    ax.set_xlabel("Average cost per review (USD, log scale)")
    ax.set_ylabel("Eval pass rate (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("Review quality vs cost")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)


def estimate_calls(cases: list[Case], candidates, repeats) -> tuple[int, int]:
    reviews = len(cases) * len(candidates) * repeats
    judges = sum(1 for c in cases if not c.clean) * len(candidates) * repeats
    return reviews, judges


def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")
