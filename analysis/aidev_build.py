"""Build the curated benchmark from the LOCAL AIDev dataset -- fully reproducible.

Pipeline (all local, no network):
  raw parquet  --aidev_difficulty.build_commit_difficulty()-->  per-commit table (86,315)
               --aidev_pool.curated_core()------------------->  the curated-core commits
               + full per-file patches, PR body, linked issues, reviews, provenance
               =  self-contained records.

Outputs (data/aidev/build/):
  difficulty_aidev.csv        - per-commit complexity+provenance table for ALL curated commits
  curated_benchmark.jsonl           - ONE self-contained record per target commit (full diff text,
                                message, PR title/body, linked issue(s), complexity, provenance)
  curated_index.csv       - flat one-row-per-commit summary (no big text) for quick scanning

Run:  cd analysis && ../.venv/bin/python aidev_build.py
(requires aidev_download.py to have been run first)
"""
import json
import os

import pandas as pd

from aidev_difficulty import build_commit_difficulty
from aidev_load import (BUILD, load_commit_patches, load_issues, load_prs,
                        load_related_issues, load_reviews)
from aidev_pool import CHURN_MIN, JAVA_FRAC_MIN, curated_core

CHURN_TIERS = [(31, 50, "T1 moderate"), (50, 100, "T2 substantial"),
               (100, 200, "T3 large"), (200, 10**12, "T4 very-large")]


def _tier(churn: float) -> str:
    for lo, hi, name in CHURN_TIERS:
        if lo <= churn < hi:
            return name
    return "T0 (<=30)"


def _reconstruct_diff(files: pd.DataFrame) -> str:
    """Stitch per-file GitHub patches into one unified-diff string (synthetic headers).
    GitHub `patch` is per-file (@@ hunks, no diff --git/+++); we add minimal headers."""
    parts = []
    for _, f in files.iterrows():
        fn = f["filename"]
        patch = "" if pd.isna(f["patch"]) else str(f["patch"])
        old = "/dev/null" if f["status"] == "added" else f"a/{fn}"
        new = "/dev/null" if f["status"] == "removed" else f"b/{fn}"
        header = f"diff --git a/{fn} b/{fn}\n--- {old}\n+++ {new}"
        parts.append(f"{header}\n{patch}" if patch else header)
    return "\n".join(parts)


def main():
    os.makedirs(BUILD, exist_ok=True)

    # 1) full per-commit table for ALL curated commits + the curated core
    print("building per-commit complexity+provenance table (all curated commits) ...")
    allc = build_commit_difficulty()
    allc.to_csv(os.path.join(BUILD, "difficulty_aidev.csv"), index=False)
    # keep a copy in analysis/out/ too (other scripts/figures read it there)
    allc.to_csv(os.path.join(os.path.dirname(__file__), "out", "difficulty_aidev.csv"), index=False)

    core = curated_core(allc).copy()
    core["tier"] = core["churn"].map(_tier)
    shas = set(core["sha"])
    print(f"  all curated commits: {len(allc):,}   ->   curated core (recipe): {len(core)}")

    # 2) full per-file patches for the core commits, grouped by sha
    print("loading full per-file patches for the curated-core commits ...")
    pat = load_commit_patches(shas)

    # 3) PR + repo + linked-issue + review context (all local)
    prs = load_prs().rename(columns={"id": "pr_id"})
    rel = load_related_issues()
    issues = load_issues().rename(columns={"id": "issue_id"})
    rel_iss = rel.merge(issues, on="issue_id", how="left")
    reviews = load_reviews()

    pr_by_id = prs.set_index("pr_id").to_dict("index")

    # 4) emit one self-contained record per core commit
    records = []
    for _, r in core.iterrows():
        sha = r["sha"]
        pid = r["pr_id"]
        files = pat[pat["sha"] == sha].sort_values("filename")
        pr = pr_by_id.get(pid, {})
        linked = rel_iss[rel_iss["pr_id"] == pid]
        prr = reviews[reviews["pr_id"] == pid]
        rec = {
            # identity
            "sha": sha, "pr_id": int(pid), "pr_number": pr.get("number"),
            "repo_full_name": r.get("repo_full_name"), "repo_url": pr.get("repo_url"),
            "html_url": pr.get("html_url"),
            "repo_language": r.get("repo_lang"), "repo_license": r.get("repo_license"),
            "repo_stars": r.get("repo_stars"),
            # candidate A = the agent/merged commit message + provenance
            "agent": r.get("agent"), "commit_message": r.get("message"),
            "commit_author": r.get("author"), "commit_committer": r.get("committer"),
            "has_ai_footer": int(r.get("has_ai_footer", 0)),
            "committer_is_bot": int(r.get("committer_is_bot", 0)),
            # complexity
            "tier": r["tier"], "churn": int(r["churn"]), "java_churn": int(r["java_churn"]),
            "java_frac_churn": round(float(r["java_frac_churn"]), 3),
            "n_files": int(r["n_files"]), "n_java_files": int(r["n_java_files"]),
            "n_nonjava_files": int(r["n_nonjava_files"]),
            "merged": bool(r.get("merged")), "task_type": r.get("task_type"),
            # PR context (the "Why")
            "pr_title": pr.get("title"), "pr_body": pr.get("body"),
            "linked_issues": [
                {"number": int(i["number"]) if pd.notna(i.get("number")) else None,
                 "title": i.get("title"), "body": i.get("body"),
                 "html_url": i.get("html_url"), "source": i.get("source")}
                for _, i in linked.iterrows()
            ],
            "n_reviews": int(len(prr)),
            # the change itself
            "changed_files": [
                {"filename": f["filename"], "status": f["status"],
                 "additions": int(f["additions"]) if pd.notna(f["additions"]) else None,
                 "deletions": int(f["deletions"]) if pd.notna(f["deletions"]) else None,
                 "patch": None if pd.isna(f["patch"]) else f["patch"]}
                for _, f in files.iterrows()
            ],
            "diff": _reconstruct_diff(files),
        }
        records.append(rec)

    # 5) write JSONL + flat index
    jsonl_path = os.path.join(BUILD, "curated_benchmark.jsonl")
    with open(jsonl_path, "w") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    idx_cols = ["sha", "pr_number", "repo_full_name", "agent", "tier", "churn", "java_churn",
                "java_frac_churn", "n_files", "n_java_files", "task_type", "has_ai_footer",
                "committer_is_bot", "n_reviews", "html_url"]
    idx = pd.DataFrame([{**{k: rec.get(k) for k in idx_cols},
                         "n_linked_issues": len(rec["linked_issues"])}
                        for rec in records])
    idx_path = os.path.join(BUILD, "curated_index.csv")
    idx.to_csv(idx_path, index=False)

    # 6) report
    print(f"\nwrote {len(records)} self-contained records:")
    print(f"  {jsonl_path}")
    print(f"  {idx_path}")
    print(f"  {os.path.join(BUILD, 'difficulty_aidev.csv')}  (all {len(allc):,} curated commits)")
    print("\ntier counts:", core["tier"].value_counts().sort_index().to_dict())
    print("with >=1 linked issue:", sum(1 for r in records if r["linked_issues"]))
    print("avg diff chars:", int(sum(len(r["diff"]) for r in records) / len(records)))


if __name__ == "__main__":
    main()
