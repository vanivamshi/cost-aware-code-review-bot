# Cost-Aware Code Review Bot

A bot that reads a GitHub pull request, finds bugs in it using an AI model, and posts review
comments. It does this **as cheaply as possible**, and it measures exactly how much each review
cost and how long it took.

## The problem

AI models can review code well, but they charge per word processed (per "token"), and stronger
models cost much more. On these prices, the strongest model in a family costs about 10 to 40
times as much as the cheapest one.

Using the strongest model for every pull request wastes money, because most pull requests are
small and simple. Using only the cheapest model misses bugs.

**The goal of this project:** find the cheapest setup that still catches real bugs, and prove it
with numbers instead of guessing.

## How it works

```
 Pull request on GitHub
          |
          v
 1. Fetch the diff (the changed lines)
          |
          v
 2. Clean it up: drop files not worth reviewing (lockfiles, images, generated code),
    and cap its size so a huge PR can't run up a huge bill
          |
          v
 3. Measure the diff and pick a model ("routing")
       small diff  -> cheap, fast model
       medium diff -> mid-price model
       large diff  -> strongest model
          |
          v
 4. Already reviewed this exact diff?  -> reuse the saved review (costs $0)
          |  no
          v
 5. Ask the model for a review: summary, verdict, and comments with file, line and severity
          |
          v
 6. Record what it cost and how long it took, then post the comments on the PR
```

Every review is logged, so you can see:
- **cost per review:** how many dollars each PR review costs
- **p95 latency:** the time that 95% of reviews finish within, so you know how slow the slowest
  ones are

## What a review looks like

The bot replies with a short summary, a verdict, and comments on specific lines. This is an
illustration of the format:

```
Automated review: request_changes

Adds a name search for users. The new query is built from user input, which allows SQL injection.

- app/users.py:14 [critical/security] The query is built with an f-string from
  `name_fragment`, so input like "' OR 1=1 --" can read or change any data.
    fix: conn.execute("SELECT ... WHERE name LIKE ?", (f"%{name_fragment}%",))

gemini-3.5-flash-lite (effort low) · 157 tokens, 6 changed lines -> small · 1.6s · $0.0007
```

The last line shows which model was used and why, how long the review took, and what it cost.

---

## The five steps of the project

| Step | What it means | Status |
|---|---|---|
| 1. Review pull requests on a public GitHub repo | The bot fetches a PR, reviews it, and can post the review back | Done |
| 2. Log tokens, latency and cost for every review | Each review records tokens used, seconds taken and dollars spent (in a local log, Redis, and optionally Langfuse) | Done |
| 3. Route small diffs to a small model, big diffs to a bigger one | Diff size decides which model is used | Done |
| 4. Add caching and chart latency and cost | Don't pay twice for the same work; show p95 latency and cost per review on a dashboard | Done |
| 5. Plot quality against cost and ship the cheapest setup that passes | Test several models on known bugs, compare quality with price, pick the cheapest that passes | First test run done; see Results |

### How money is saved

1. **Routing.** Most PRs are small, so most reviews go to the cheapest model.
2. **Budgets.** Very large diffs are capped. Files that don't fit are skipped and *listed in the
   review*, so nothing is silently ignored. Each model also has a limit on how long its answer
   can be.
3. **Caching, two kinds:**
   - The review instructions sent with every request never change, so the AI provider can cache
     them and charge less for repeats ("prompt caching").
   - If the exact same diff is reviewed again, the saved review is reused for free ("response
     cache", stored in Redis).

---

## Results

### How the test works

We can't judge quality from cost alone, so the project includes a test set in `eval/cases/`:

- **7 pull requests with a known, planted bug.** The bugs are SQL injection, an off-by-one error,
  a removed `None` check, a race condition, an insecure password-style comparison, a file that is
  never closed, and a shared default list.
- **3 clean pull requests** with no bug, to check that the bot doesn't invent problems.

Some of these PRs are small. Others are large, with the bug hidden among hundreds of lines of
correct code.

Each model reviews every test PR. A review **passes** if it finds the planted bug, or, for a
clean PR, if it raises no serious false alarm.

### What we found (test run on 2026-12-11, Gemini models)

![Review quality vs cost](docs/quality_vs_cost.png)

*Each dot is one model. Higher means more test PRs passed; further right means more expensive.
The star is the routed setup, which uses a different model for each diff size.*

| Model | Test PRs it completed | Passed | Average cost per review |
|---|---|---|---|
| gemini-3.1-flash-lite | 6 of 10 | 100% | $0.0013 |
| gemini-3.5-flash-lite | 10 of 10 | 90% | $0.0016 |
| gemini-3.8-flash | 2 of 10 | 100% | $0.0041 |
| gemini-4-hydrogen | 5 of 10 | 100% | $0.0136 |
| gemini-3.6-flash | 0 of 10 (daily free limit reached) | – | – |

Costs are what the reviews would cost at Google's paid prices. The test ran on a free key, so it
actually cost $0.

**Cheapest model that passed, for each PR size:**

| PR size | Model chosen | Passed | Average cost |
|---|---|---|---|
| Small | gemini-3.5-flash-lite | 4 of 4 | $0.0006 |
| Medium | gemini-3.1-flash-lite | 3 of 3 | $0.0012 |
| Large | gemini-4-hydrogen | 3 of 3 | $0.0171 |
| **All sizes, routed** | | **10 of 10** | **$0.0057 per review** |

**In plain words:**

- **Every review that completed found its bug.** That includes cheap models on small PRs.
- **The only failure was a false alarm.** The cheapest model flagged a "major" problem in a large
  PR that only changed a version number. Large PRs need a stronger model, which is exactly what
  routing does.
- **Routing paid off.** It cost about $0.0057 per review on average. Sending every PR to the
  strong model cost about $0.0136, around 2.4 times more, with the same results on these tests.
- **Speed:** the cheapest model answered in about 2 to 3 seconds.

### How much to trust these numbers

This was a first, small test, so treat it as a promising early signal, not proof.

- **Few tests.** There are only 10 test PRs, each reviewed once.
- **Incomplete.** Google's free service was overloaded during the run: 17 of 50 requests failed
  and one model ran out of free requests. Those were left out, so some models weren't tested on
  every PR.
- **Simple grading.** A review counted as finding the bug if it used the right words (for
  example "SQL injection") about the right file. A stricter check, where a second AI model grades
  each review, is built in but wasn't used, to save the free quota.
- **Speed numbers are rough.** Apart from the cheapest model, latency measured during the
  overload isn't reliable.
- **Claude not tested live.** The bot also supports Anthropic's Claude models, but no Claude key
  was available, so that path is only covered by offline tests.

**Next:** re-run on a paid key or when the service is less busy, add real PRs to the test set,
then lock in the winning setup with `reviewbot eval --ship`.

---

## Try it yourself

### 1. Install

You need Python 3.10 or later.

```bash
git clone https://github.com/vanivamshi/cost-aware-code-review-bot.git && cd cost-aware-code-review-bot
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

### 2. Add an API key

Copy the example settings file:

```bash
cp .env.example .env
```

Then open `.env` and set **one** of these:

- `GOOGLE_API_KEY=...` to use Gemini. A free key is available from Google AI Studio.
- `ANTHROPIC_API_KEY=...` to use Claude.

To let the bot post comments on GitHub, also set `GITHUB_TOKEN`. Reading public PRs works
without it.

### 3. Review a pull request

```bash
# Print a review of any public PR
reviewbot review https://github.com/owner/repo/pull/123

# Or review one of the included test PRs, no GitHub needed
reviewbot review --diff-file eval/cases/s1_sql_injection/diff.patch

# Post the review on the PR (needs GITHUB_TOKEN)
reviewbot review https://github.com/owner/repo/pull/123 --post
```

### 4. See cost and latency

```bash
reviewbot stats     # table of reviews, p50/p95 latency and cost per model
reviewbot report    # saves a chart to reports/latency_cost.png
```

### Optional extras

- **Dashboard and cache.** `docker compose up -d redis prometheus grafana` starts Redis (the
  review cache) and a Grafana dashboard at http://localhost:3000. Run `reviewbot serve` so the
  dashboard has data to read.
- **Automatic reviews.** `reviewbot serve` also listens for GitHub webhooks at `/webhook`, so
  every new PR gets reviewed. Set `GITHUB_WEBHOOK_SECRET` in `.env` and the same secret in the
  repo's webhook settings.
- **Langfuse tracing.** Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` to see every review
  with its tokens, cost and latency in Langfuse.
- **Run the quality test.** `reviewbot eval --grader keywords` runs the test set. Add `--ship`
  to save the cheapest passing setup to `routing.json`, which the bot then uses.
- **Run the code tests** (offline, no API key needed): `pytest -q`

---

## Reference

### Which model gets used

| Diff size | Rule | Gemini | Claude |
|---|---|---|---|
| Small | up to ~1,500 tokens and 80 changed lines | gemini-2.5-flash-lite | claude-haiku-5-5 |
| Medium | up to ~8,000 tokens and 400 changed lines | gemini-3.8-flash | claude-sonnet-5-5 |
| Large | anything bigger | gemini-4-carbon | claude-opus-5-5 |

These are the built-in defaults; `routing.json`, written by `reviewbot eval --ship`, replaces
them.

- **Risky files.** Paths containing auth, crypto, payment, `migrations/`, or ending in `.sql` move
  the review up one size, because mistakes there are expensive.
- **Overlong answers.** If a model's answer is cut off for being too long, the bot retries once
  with the next model up.
- **Which provider.** If both keys are set, Claude is used; set `REVIEWBOT_PROVIDER=gemini` to
  force Gemini.

### Project layout

```
reviewbot/
  cli.py         the `reviewbot` command
  github.py      fetch PRs, post reviews
  diff.py        read the diff, drop unneeded files, apply the size cap
  router.py      pick small / medium / large
  providers.py   talk to Claude or Gemini
  reviewer.py    the review pipeline: cache, model call, record results
  prompts.py     the review instructions sent to the model
  pricing.py     price list, cost calculation
  store.py       review log (Redis + data/reviews.jsonl), latency and cost statistics
  telemetry.py   Langfuse logging
  metrics.py     numbers for the Grafana dashboard
  server.py      webhook server
  evaluate.py    the quality-vs-cost test
eval/cases/      the 10 test pull requests
docs/            results chart and summary
infra/           Prometheus and Grafana configuration
tests/           offline code tests
```

### Prices used (US dollars per 1 million tokens)

| Model | Input | Output |
|---|---|---|
| gemini-2.5-flash-lite | 0.10 | 0.40 |
| gemini-3.1-flash-lite | 0.25 | 1.50 |
| gemini-3.5-flash-lite | 0.30 | 2.50 |
| gemini-3.8-flash | 0.75 | 3.75 (doubles from 2027-01-01) |
| gemini-4-hydrogen | 1.50 | 7.50 |
| gemini-4-neon | 3.00 | 15.00 |
| gemini-4-carbon | 4.00 | 20.00 |
| claude-haiku-5-5 | 0.10 | 0.50 |
| claude-sonnet-5-5 | 2.00 | 10.00 |
| claude-opus-5-5 | 4.00 | 20.00 |

Prices change, so check the providers' pricing pages before relying on these. They live in
`reviewbot/pricing.py`.
