"""Verify frozen local research checkouts. --fetch requests missing repos only."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
from subprocess import check_output
from tempfile import TemporaryDirectory

INDEX = Path(__file__).resolve().parents[2] / "docs/last-word/github-annex.md"
PIN = re.compile(
    r"^\| \[([\w.-]+/[\w.-]+)\]\(https://github\.com/\1/blob/([0-9a-f]{40})/([\w./-]+)\) \| (\d{4}-\d\d-\d\d) \|",
    re.M,
)


def read_index():
    rows = PIN.findall(INDEX.read_text(encoding="utf-8"))
    if len(rows) != 22 or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Check all twenty-two links and commit dates")
    for repo, _, entry, _ in rows:
        if any(
            p in ("", ".", "..") or p.startswith("-")
            for p in (repo + "/" + entry).split("/")
        ):
            raise ValueError("Invalid source path")
    return rows


def verify(base, row, fetch=False):
    repo, sha, entry, date = row
    root = base / repo
    if not root.resolve().is_relative_to(base.resolve()):
        raise ValueError("Unexpected annex path")
    url = f"https://github.com/{repo}.git"

    def git(where, *args):
        return check_output(
            ["git", "-C", str(where), "-c", "core.hooksPath=/dev/null", *args],
            env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"},
            text=True,
        ).strip()

    if fetch and not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root.parent) as temp:
            stage = Path(temp) / "snapshot"
            stage.mkdir()
            git(stage, "init", "-q")
            git(stage, "remote", "add", "origin", url)
            git(stage, "fetch", "--depth=1", "--no-tags", "origin", sha)
            git(stage, "checkout", "-q", "--detach", sha)
            if root.exists():
                raise FileExistsError(root)
            stage.rename(root)
    if not (root / ".git").is_dir() or git(root, "rev-parse", "HEAD") != sha:
        raise ValueError(f"Missing snapshot or wrong commit for {repo}")
    if git(root, "remote", "get-url", "origin") != url:
        raise ValueError(f"Wrong source for {repo}")
    stamp = datetime.fromtimestamp(
        int(git(root, "log", "-1", "--format=%ct")), timezone.utc
    )
    if str(stamp.date()) != date:
        raise ValueError(f"Wrong date for {repo}")
    git(root, "fsck", "--no-progress", "--no-dangling")
    if git(root, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Tracked files changed in {repo}")
    if git(root, "rev-parse", f"HEAD:{entry}") != git(
        root, "hash-object", "--no-filters", entry
    ):
        raise ValueError(f"Changed source {repo}/{entry}")
    return repo, sha, git(root, "rev-parse", "HEAD^{tree}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--fetch", action="store_true", help="Fetch missing checkouts from GitHub"
    )
    args = p.parse_args()
    for row in read_index():
        print(*verify(args.folder, row, args.fetch), flush=True)
