#!/usr/bin/env python3
"""
Validate temporal ordering: was each PR opened BEFORE or AFTER the commit it contains?

WHY: OMG/OMEGA feed PR title+body into commit-message generation. That is only temporally
legitimate if the commit comes from the PR (e.g. squash-merge), not if the commit predates the PR
(normal workflow: commit -> push -> open PR). We test it on our 366.

DATA: the local AIDev mirror has PR timestamps (pull_request.created_at) but NO commit timestamps
(pr_commits/pr_commit_details store only author/committer logins; timeline 'committed' events have
null created_at). So we fetch each commit's date from the GitHub API and compare to PR.created_at.

RUN:  GH_TOKEN=<your_token> .venv/bin/python analysis/aidev_pr_commit_timing.py
      (authenticated: 5000 req/hr; 366 commits ~ a couple minutes. Results cached, safe to re-run.)
OUT:  analysis/out/pr_commit_timing.csv  + a printed summary.
"""
import json, os, sys, time, glob
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/aidev/build/curated_benchmark.jsonl"
OUT = ROOT / "analysis/out/pr_commit_timing.csv"
CACHE = ROOT / "analysis/out/.commit_dates_cache.json"

TOKEN = os.getenv("GH_TOKEN") or os.getenv("GITHUB_API_TOKEN") or os.getenv("GITHUB_TOKEN")
if not TOKEN:
    sys.exit("No token. Set GH_TOKEN=<github token> (needs public_repo scope) and re-run.")
HEAD = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json"}


def commit_date(repo, sha, cache):
    key = f"{repo}@{sha}"
    if key in cache:
        return cache[key]
    url = f"https://api.github.com/repos/{repo}/commits/{sha}"
    for attempt in range(4):
        r = requests.get(url, headers=HEAD, timeout=30)
        if r.status_code == 200:
            c = r.json()["commit"]
            out = {"committer": c["committer"]["date"], "author": c["author"]["date"]}
            cache[key] = out
            return out
        if r.status_code == 403 and "rate limit" in r.text.lower():
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(5, reset - int(time.time()) + 2)
            print(f"  rate-limited, sleeping {wait}s ...")
            time.sleep(wait)
            continue
        cache[key] = None  # 404/422 (rebased away, repo moved, etc.)
        return None
    return None


def main():
    recs = [json.loads(l) for l in open(BENCH)]
    pr = pd.read_parquet(glob.glob(str(ROOT / "data/aidev/raw/pull_request*.parquet"))[0],
                         columns=["id", "created_at", "merged_at"])
    pr_created = dict(zip(pr["id"], pd.to_datetime(pr["created_at"], utc=True, errors="coerce")))

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in enumerate(recs, 1):
        repo, sha, pid = r["repo_full_name"], r["sha"], r["pr_id"]
        cd = commit_date(repo, sha, cache)
        ptime = pr_created.get(pid)
        rows.append({
            "sha": sha, "repo": repo, "pr_id": pid, "tier": r["tier"],
            "commit_committer_date": cd["committer"] if cd else None,
            "commit_author_date": cd["author"] if cd else None,
            "pr_created_at": ptime.isoformat() if pd.notna(ptime) else None,
        })
        if i % 25 == 0:
            CACHE.write_text(json.dumps(cache)); print(f"  {i}/{len(recs)} ...")
    CACHE.write_text(json.dumps(cache))

    df = pd.DataFrame(rows)
    df["c"] = pd.to_datetime(df["commit_committer_date"], utc=True, errors="coerce")
    df["p"] = pd.to_datetime(df["pr_created_at"], utc=True, errors="coerce")
    have = df.dropna(subset=["c", "p"]).copy()
    have["dh"] = (have["p"] - have["c"]).dt.total_seconds() / 3600.0
    df.drop(columns=["c", "p"]).to_csv(OUT, index=False)

    n = len(have)
    after = (have["dh"] > 0).sum()
    before = (have["dh"] < 0).sum()
    print(f"\n=== PR vs COMMIT timing on our benchmark ===")
    print(f"commits with both timestamps: {n}/{len(df)}  (missing commit date: {df['commit_committer_date'].isna().sum()})")
    print(f"  PR opened AFTER the commit   : {after} ({100*after/n:.0f}%)  <- PR context is post-hoc (leakage risk)")
    print(f"  PR opened BEFORE the commit  : {before} ({100*before/n:.0f}%)  <- commit pushed during review")
    print(f"  median (PR - commit): {have['dh'].median():.1f}h   |  PR >24h after commit: {(have['dh']>24).sum()}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
