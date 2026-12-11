"""Step 01: fetch PRs from a public GitHub repo and post reviews."""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

API = "https://api.github.com"
_PR_URL = re.compile(r"github\.com/([^/]+)/([^/]+)/pull/(\d+)")


@dataclass
class PullRequest:
    owner: str
    repo: str
    number: int
    title: str
    body: str
    head_sha: str
    diff: str

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.repo}#{self.number}"


def parse_pr_ref(ref: str) -> tuple[str, str, int]:
    """Accepts https://github.com/o/r/pull/123 or o/r#123."""
    if m := _PR_URL.search(ref):
        return m.group(1), m.group(2), int(m.group(3))
    if m := re.fullmatch(r"([^/\s]+)/([^#\s]+)#(\d+)", ref.strip()):
        return m.group(1), m.group(2), int(m.group(3))
    raise ValueError(f"Not a PR reference: {ref!r} (use https://github.com/o/r/pull/N or o/r#N)")


class GitHub:
    def __init__(self, token: str | None):
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                   "User-Agent": "cost-aware-review-bot"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.http = httpx.Client(base_url=API, headers=headers, timeout=30)
        self.has_token = bool(token)

    def get_pr(self, owner: str, repo: str, number: int) -> PullRequest:
        meta = self.http.get(f"/repos/{owner}/{repo}/pulls/{number}")
        meta.raise_for_status()
        m = meta.json()
        diff = self.http.get(f"/repos/{owner}/{repo}/pulls/{number}",
                             headers={"Accept": "application/vnd.github.diff"})
        diff.raise_for_status()
        return PullRequest(owner, repo, number, m["title"], m.get("body") or "",
                           m["head"]["sha"], diff.text)

    def post_review(self, pr: PullRequest, body: str, comments: list[dict]) -> str:
        """Posts a COMMENT review (never approves/blocks on a bot's say-so).
        `comments`: [{"path", "line", "body"}] on the RIGHT side of the diff."""
        if not self.has_token:
            raise RuntimeError("GITHUB_TOKEN is required to post reviews")
        payload = {"commit_id": pr.head_sha, "body": body, "event": "COMMENT",
                   "comments": [{**c, "side": "RIGHT"} for c in comments]}
        r = self.http.post(f"/repos/{pr.owner}/{pr.repo}/pulls/{pr.number}/reviews", json=payload)
        if r.status_code == 422 and comments:
            # A line GitHub won't accept: fall back to a body-only review so nothing is lost.
            extra = "\n".join(f"- `{c['path']}:{c['line']}`: {c['body']}" for c in comments)
            payload.update(comments=[], body=body + "\n\n**Inline comments:**\n" + extra)
            r = self.http.post(f"/repos/{pr.owner}/{pr.repo}/pulls/{pr.number}/reviews", json=payload)
        r.raise_for_status()
        return r.json().get("html_url", "")
