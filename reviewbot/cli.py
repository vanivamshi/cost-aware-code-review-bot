"""reviewbot CLI.

  reviewbot review https://github.com/owner/repo/pull/123 [--post] [--tier small|medium|large]
  reviewbot review --diff-file my.patch
  reviewbot serve                       # webhook + /metrics
  reviewbot stats                       # p50/p95 latency and cost per review, per model
  reviewbot report                      # charts -> reports/latency_cost.png
  reviewbot eval [--ship] [--yes]       # quality vs cost; writes routing.json with --ship
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import RoutingConfig, Settings


def _store(settings: Settings):
    from .store import Store

    return Store(settings.redis_url, settings.data_dir, settings.cache_ttl)


def cmd_review(args) -> int:
    from .github import GitHub, PullRequest, parse_pr_ref
    from .providers import RateLimited
    from .reviewer import Reviewer, ReviewError
    from .service import review_pr

    settings = Settings()
    reviewer = Reviewer(_store(settings), RoutingConfig.load(args.routing))
    gh = GitHub(settings.github_token)
    if args.diff_file:
        diff = Path(args.diff_file).read_text()
        pr = PullRequest("local", "local", 0, args.title or Path(args.diff_file).name, "", "", diff)
        if args.post:
            print("--post needs a PR reference, not --diff-file", file=sys.stderr)
            return 2
    else:
        pr = gh.get_pr(*parse_pr_ref(args.pr))
    try:
        outcome, body, url = review_pr(gh, reviewer, pr, post=args.post, source="cli",
                                       force_tier=args.tier, use_cache=not args.no_cache)
    except (ReviewError, RateLimited) as e:
        print(f"Review failed: {e}", file=sys.stderr)
        return 1
    finally:
        reviewer.tracer.flush()
    if args.json:
        print(json.dumps(outcome.review.model_dump(), indent=2))
    else:
        print(body)
        for c in outcome.review.comments:
            print(f"\n- {c.file}:{c.line} [{c.severity}/{c.category}] {c.message}")
            if c.suggestion.strip():
                print("    fix: " + c.suggestion.strip().replace("\n", "\n         "))
    if url:
        print(f"\nPosted: {url}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from .server import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def cmd_stats(args) -> int:
    from .report import print_stats

    records = _store(Settings()).records()
    if not args.include_eval:
        records = [r for r in records if r.get("source") != "eval"]
    print_stats(records)
    return 0


def cmd_report(args) -> int:
    from .report import chart

    records = [r for r in _store(Settings()).records() if r.get("source") != "eval"]
    if not records:
        print("No reviews recorded yet.")
        return 1
    chart(records, Path(args.out))
    print(f"Wrote {args.out}")
    return 0


def cmd_eval(args) -> int:
    from . import evaluate as ev
    from .reviewer import Reviewer

    cfg = RoutingConfig.load(args.routing)
    cases = ev.load_cases(Path(args.cases))
    if args.only:
        cases = [c for c in cases if c.id in set(args.only.split(","))]
    candidates = ev.default_candidates()
    if args.candidates:
        candidates = [tuple(x.split("@")) for x in args.candidates.split(",")]

    buckets = {c.id: ev.bucket_of(c, cfg) for c in cases}
    reviews, judges = ev.estimate_calls(cases, candidates, args.repeats)
    if args.grader == "keywords":
        judges = 0
    print(f"{len(cases)} cases (" + ", ".join(f"{b}={list(buckets.values()).count(b)}"
                                              for b in ("small", "medium", "large")) + ")")
    print(f"{len(candidates)} candidates x {args.repeats} repeat(s): {reviews} review calls + "
          f"{judges} judge calls ({'@'.join(ev.judge_model())}). This spends real API credits.")
    if not args.yes:
        if input("Proceed? [y/N] ").strip().lower() != "y":
            return 1

    settings = Settings()
    reviewer = Reviewer(_store(settings), cfg)
    prev = json.loads(Path(args.resume).read_text()) if args.resume else None
    rows = ev.run_eval(reviewer, cases, candidates, args.repeats, args.workers, args.grader, prev)
    reviewer.tracer.flush()

    out_dir = Path(args.out) / ev.timestamp()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.json").write_text(json.dumps(rows, indent=2))

    print(f"\n{'candidate':<32}{'graded':>7}{'pass':>7}{'avg $':>10}{'p95 s':>8}{'skipped':>9}")
    for key, v in sorted(ev.aggregate(rows).items(), key=lambda kv: (kv[1]["n"] == 0, kv[1]["avg_cost_usd"])):
        if not v["n"]:
            print(f"{key:<32}{0:>7}{'-':>7}{'-':>10}{'-':>8}{v['skipped']:>9}")
            continue
        print(f"{key:<32}{v['n']:>7}{v['pass_rate']:>7.0%}{v['avg_cost_usd']:>10.5f}"
              f"{v['p95_latency_s']:>8.1f}{v['skipped']:>9}")

    shipped, decisions = ev.choose_shipping(rows, RoutingConfig.load(args.routing), args.threshold)
    routed = ev.routed_point(rows, shipped)
    ev.plot(rows, routed, args.threshold, out_dir / "quality_vs_cost.png")
    summary = {"threshold": args.threshold, "decisions": decisions, "routed": routed,
               "by_candidate": ev.aggregate(rows)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\nPer-bucket choice:")
    for b, d in decisions.items():
        print(f"  {b:<7} {d.get('shipped', d.get('kept'))}  ({d['why']})")
    if routed:
        print(f"Routed setup: pass {routed['pass_rate']:.0%}, ${routed['avg_cost_usd']:.4f}/review, "
              f"p95 {routed['p95_latency_s']:.1f}s")
    print(f"Results: {out_dir}")
    if args.ship:
        shipped.save(args.routing)
        print(f"Shipped -> {args.routing}")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="reviewbot", description="Cost-aware Claude PR reviewer")
    p.add_argument("--routing", default="routing.json", help="routing config path")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("review", help="review one PR")
    r.add_argument("pr", nargs="?", help="https://github.com/o/r/pull/N or o/r#N")
    r.add_argument("--diff-file", help="review a local .patch instead of a PR")
    r.add_argument("--title", help="title for --diff-file")
    r.add_argument("--post", action="store_true", help="post the review to GitHub")
    r.add_argument("--tier", choices=["small", "medium", "large"], help="skip routing")
    r.add_argument("--no-cache", action="store_true", help="bypass the Redis response cache")
    r.add_argument("--json", action="store_true")
    r.set_defaults(fn=cmd_review)

    s = sub.add_parser("serve", help="webhook server + /metrics")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    st = sub.add_parser("stats", help="p50/p95 latency and cost per review")
    st.add_argument("--include-eval", action="store_true")
    st.set_defaults(fn=cmd_stats)

    rp = sub.add_parser("report", help="latency/cost charts")
    rp.add_argument("--out", default="reports/latency_cost.png")
    rp.set_defaults(fn=cmd_report)

    e = sub.add_parser("eval", help="quality vs cost; pick cheapest passing setup")
    e.add_argument("--cases", default="eval/cases")
    e.add_argument("--only", help="comma-separated case ids")
    e.add_argument("--candidates", help="comma-separated model@effort list")
    e.add_argument("--repeats", type=int, default=1)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--threshold", type=float, default=0.85)
    e.add_argument("--grader", choices=["judge", "keywords"], default="judge",
                   help="judge = LLM grader; keywords = free deterministic match on case keywords")
    e.add_argument("--out", default="eval/results")
    e.add_argument("--resume", help="rows.json from an earlier run: reuse graded rows")
    e.add_argument("--ship", action="store_true", help="write the winning config to --routing")
    e.add_argument("--yes", action="store_true", help="don't ask before spending")
    e.set_defaults(fn=cmd_eval)

    args = p.parse_args(argv)
    if args.cmd == "review" and not (args.pr or args.diff_file):
        p.error("review needs a PR reference or --diff-file")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
