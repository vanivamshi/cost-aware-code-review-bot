"""Step 04 (offline): chart p95 latency and cost per review from the review log."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .store import percentile, summarize


def print_stats(records: list[dict]) -> None:
    s = summarize(records)
    if not s:
        print("No reviews recorded yet.")
        return
    hdr = f"{'model':<20}{'reviews':>8}{'p50 s':>8}{'p95 s':>8}{'avg $':>10}{'p95 $':>10}{'total $':>10}{'resp-cache':>11}{'prompt-cache':>13}"
    print(hdr)
    print("-" * len(hdr))
    for model, v in sorted(s.items(), key=lambda kv: kv[0] == "ALL"):
        print(f"{model:<20}{v['reviews']:>8}{v['p50_latency_s']:>8.2f}{v['p95_latency_s']:>8.2f}"
              f"{v['avg_cost_usd']:>10.4f}{v['p95_cost_usd']:>10.4f}{v['total_cost_usd']:>10.4f}"
              f"{v['response_cache_hit_rate']:>10.0%} {v['prompt_cache_read_ratio']:>12.0%}")


def chart(records: list[dict], out_png: Path, window: int = 20) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = sorted(records, key=lambda r: r["ts"])
    models = sorted({r["model"] for r in records})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for m in models:
        rs = [r for r in records if r["model"] == m]
        ts = [datetime.fromisoformat(r["ts"]) for r in rs]
        p95 = [percentile([x["latency_s"] for x in rs[max(0, i - window + 1): i + 1]], 95)
               for i in range(len(rs))]
        cost = [sum(x["cost_usd"] for x in rs[max(0, i - window + 1): i + 1]) / len(rs[max(0, i - window + 1): i + 1])
                for i in range(len(rs))]
        a1.plot(ts, p95, marker=".", label=m)
        a2.plot(ts, cost, marker=".", label=m)
    a1.set_ylabel(f"p95 latency, s (rolling {window})")
    a2.set_ylabel(f"cost / review, USD (rolling {window})")
    a1.set_title("Review latency and cost by model")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
