"""AIDev (hao-li/AIDev) loaders for the curated ">100-star" subset ("AIDev-pop").

Reads LOCAL parquet under data/aidev/raw/ (populated once by aidev_download.py).
Nothing here touches the network -- if a file is missing it tells you to run the
downloader. Curated-subset configs (the non-`all_` ones), verified against the HF
datasets-server API:
  pull_request (33,596)  repository (2,807)   pr_commits (88,576)
  pr_commit_details (711,923 file-rows)       related_issue (4,923)
  issue (4,614)          pr_task_type (33,596)  pr_reviews / pr_comments / pr_timeline

Link keys: PR.id -> pr_commits.pr_id -> commit.sha -> pr_commit_details.sha;
PR.id -> related_issue.pr_id -> issue.id; PR.repo_id -> repository.id.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data", "aidev", "raw")
BUILD = os.path.join(ROOT, "data", "aidev", "build")

os.makedirs(BUILD, exist_ok=True)


def _path(config: str) -> str:
    p = os.path.join(RAW, f"{config}.parquet")
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"missing {p}\n  -> run:  cd analysis && ../.venv/bin/python aidev_download.py")
    return p


def _read(config: str, columns=None) -> pd.DataFrame:
    return pd.read_parquet(_path(config), columns=columns)


def load_prs() -> pd.DataFrame:
    """Curated PRs (33,596). Agent author in `agent`; merge state in `merged_at`."""
    return _read("pull_request",
                 ["id", "number", "title", "body", "agent", "user", "user_id",
                  "state", "merged_at", "repo_id", "repo_url", "html_url"])


def load_repos() -> pd.DataFrame:
    """Curated repos (2,807) with primary `language`, `license`, `stars`, `forks`."""
    return _read("repository", ["id", "full_name", "language", "license", "stars", "forks"])


def load_commits() -> pd.DataFrame:
    """Per-commit metadata (88,576). `message` is the AGENT'S OWN commit message (candidate A)."""
    return _read("pr_commits", ["sha", "pr_id", "author", "committer", "message"])


def load_related_issues() -> pd.DataFrame:
    return _read("related_issue", ["pr_id", "issue_id", "source"])


def load_issues() -> pd.DataFrame:
    return _read("issue", ["id", "number", "title", "body", "state", "html_url"])


def load_task_type() -> pd.DataFrame:
    """Auto-classified Conventional-Commit category per PR (keyed by PR id)."""
    return _read("pr_task_type", ["id", "type", "confidence"])


def load_reviews() -> pd.DataFrame:
    return _read("pr_reviews", ["id", "pr_id", "user", "user_type", "state", "submitted_at", "body"])


def load_commit_details_lean(refresh: bool = False) -> pd.DataFrame:
    """Per-FILE change rows for every curated commit, slimmed for complexity analysis.

    One row per (sha, file): sha, pr_id, filename, status, additions, deletions, changes,
    patch_present. Cached (without heavy patch text) under data/aidev/build/.
    `patch` is missing for large patches (GitHub omits them) -> patch_present flags those.
    """
    cache_path = os.path.join(BUILD, "pr_commit_details_lean.parquet")
    if os.path.exists(cache_path) and not refresh:
        return pd.read_parquet(cache_path)
    det = _read("pr_commit_details",
                ["sha", "pr_id", "filename", "status", "additions", "deletions", "changes", "patch"])
    det["patch_present"] = det["patch"].notna() & (det["patch"].astype(str).str.len() > 0)
    det = det.drop(columns=["patch"])
    # a commit sha can appear under multiple pr_ids (same diff); dedupe per (sha, file)
    # so churn/file-count sums in aidev_difficulty are not double-counted
    det = det.drop_duplicates(subset=["sha", "filename"]).reset_index(drop=True)
    det.to_parquet(cache_path, index=False)
    return det


def load_commit_patches(shas) -> pd.DataFrame:
    """Full per-file `patch` text for a SET of commit shas (heavy; used when the actual
    diff string is needed -- reconstruction / export). Reads local pr_commit_details."""
    shas = set(shas)
    det = _read("pr_commit_details",
                ["sha", "pr_id", "filename", "status", "additions", "deletions", "changes", "patch"])
    det = det[det["sha"].isin(shas)]
    # a commit sha can appear under multiple pr_ids (same diff) -> dedupe per (sha, file)
    det = det.drop_duplicates(subset=["sha", "filename"]).reset_index(drop=True)
    return det


if __name__ == "__main__":
    prs = load_prs()
    repos = load_repos()
    det = load_commit_details_lean()
    print(f"PRs={len(prs):,}  repos={len(repos):,}  file-rows={len(det):,}  "
          f"distinct commits={det['sha'].nunique():,}")
    print(f"raw dir   : {RAW}")
    print(f"lean cache: {os.path.join(BUILD, 'pr_commit_details_lean.parquet')}")
