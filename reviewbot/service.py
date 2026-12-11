"""Glue: fetch PR -> review -> (optionally) post to GitHub."""

from __future__ import annotations

from .github import GitHub, PullRequest
from .reviewer import Comment, Reviewer, ReviewOutcome, comment_markdown, format_markdown


def split_comments(o: ReviewOutcome) -> tuple[list[Comment], list[Comment]]:
    """Comments GitHub can anchor inline vs ones that must go in the review body."""
    commentable = o.prepared.commentable()
    placed, unplaced = [], []
    for c in o.review.comments:
        (placed if c.line in commentable.get(c.file, set()) else unplaced).append(c)
    return placed, unplaced


def review_pr(gh: GitHub, reviewer: Reviewer, pr: PullRequest, *, post: bool, source: str,
              force_tier: str | None = None, use_cache: bool = True) -> tuple[ReviewOutcome, str, str | None]:
    outcome = reviewer.review(title=pr.title, body=pr.body, diff_text=pr.diff, source=source,
                              force_tier=force_tier, use_cache=use_cache)
    placed, unplaced = split_comments(outcome)
    body = format_markdown(outcome, unplaced)
    url = None
    if post:
        url = gh.post_review(pr, body, [{"path": c.file, "line": c.line, "body": comment_markdown(c)}
                                        for c in placed])
    return outcome, body, url
