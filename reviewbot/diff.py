"""Unified-diff parsing, filtering, token estimation and budgeting."""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field

# Files that cost tokens but rarely deserve review.
DEFAULT_IGNORE = [
    "*.lock", "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "poetry.lock", "Cargo.lock",
    "go.sum", "*.min.js", "*.min.css", "*.map", "*.svg", "*.png", "*.jpg", "*.gif", "*.ico",
    "*.pdf", "dist/*", "build/*", "vendor/*", "*/vendor/*", "*_pb2.py", "*.pb.go", "*.snap",
]

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class FileDiff:
    path: str
    text: str
    added: int = 0
    removed: int = 0
    binary: bool = False
    # New-file line numbers a review comment may attach to (added + context lines).
    commentable_lines: set[int] = field(default_factory=set)

    @property
    def changed_lines(self) -> int:
        return self.added + self.removed

    @property
    def est_tokens(self) -> int:
        return estimate_tokens(self.text)


def estimate_tokens(text: str) -> int:
    """Cheap, offline estimate (~3.5 chars/token for code). Used for routing, not billing."""
    return max(1, int(len(text) / 3.5))


def parse_diff(diff_text: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    current: FileDiff | None = None
    buf: list[str] = []
    new_line = 0

    def flush():
        if current is not None:
            current.text = "\n".join(buf)
            files.append(current)

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            flush()
            buf = [line]
            m = re.match(r"diff --git a/(.+?) b/(.+)$", line)
            current = FileDiff(path=m.group(2) if m else line.split()[-1], text="")
            continue
        if current is None:
            continue
        buf.append(line)
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target != "/dev/null":
                current.path = target[2:] if target.startswith("b/") else target
        elif line.startswith("Binary files"):
            current.binary = True
        elif (m := _HUNK_RE.match(line)):
            new_line = int(m.group(3))
        elif line.startswith("+") and not line.startswith("+++"):
            current.added += 1
            current.commentable_lines.add(new_line)
            new_line += 1
        elif line.startswith("-") and not line.startswith("---"):
            current.removed += 1
        elif line.startswith(" "):
            current.commentable_lines.add(new_line)
            new_line += 1
    flush()
    return files


@dataclass
class PreparedDiff:
    files: list[FileDiff]
    skipped: list[tuple[str, str]]  # (path, reason)

    @property
    def text(self) -> str:
        return "\n".join(f.text for f in self.files)

    @property
    def est_tokens(self) -> int:
        return estimate_tokens(self.text)

    @property
    def changed_lines(self) -> int:
        return sum(f.changed_lines for f in self.files)

    def commentable(self) -> dict[str, set[int]]:
        return {f.path: f.commentable_lines for f in self.files}


def prepare_diff(diff_text: str, max_tokens: int, ignore: list[str] | None = None) -> PreparedDiff:
    """Drop ignored/binary files, then enforce the input token budget.

    Files that don't fit are skipped *explicitly* (reported to the model and in the review),
    never silently truncated. Smaller files are kept first so the most files get reviewed.
    """
    patterns = DEFAULT_IGNORE if ignore is None else ignore
    kept, skipped = [], []
    for f in parse_diff(diff_text):
        if f.binary:
            skipped.append((f.path, "binary"))
        elif any(fnmatch.fnmatch(f.path, p) for p in patterns):
            skipped.append((f.path, "ignored (generated/lockfile/asset)"))
        else:
            kept.append(f)

    budgeted, used = [], 0
    for f in sorted(kept, key=lambda f: f.est_tokens):
        if used + f.est_tokens <= max_tokens:
            budgeted.append(f)
            used += f.est_tokens
        else:
            skipped.append((f.path, f"over token budget ({f.est_tokens} est. tokens)"))
    order = {f.path: i for i, f in enumerate(kept)}
    budgeted.sort(key=lambda f: order[f.path])  # restore original file order
    return PreparedDiff(files=budgeted, skipped=skipped)
