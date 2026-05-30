"""Step 2 - per-commit difficulty signals, built only from the released CSVs.

The three "easy-commit" signals we care about (user's framing):
  1. DIFF SIZE        - how much code actually changed
  2. HM LENGTH        - length of the human-written commit message
  3. CONTEXT SIZE     - size of the surrounding context fed to the model

We parse the unified `git_diff` directly (robust, transparent; agrees with the
add/remove/replace chunking concept in omega/common/diff_narrator.py).
"""
import re
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

CONTEXT_FIELDS = [
    "changed_method_summaries",
    "changed_class_functionality_summary",
    "associated_issues",
    "associated_pull_requests",
    "changed_files_importance",
]


def _diff_stats(diff: str) -> dict:
    diff = "" if diff is None or (isinstance(diff, float) and np.isnan(diff)) else str(diff)
    lines = diff.split("\n")
    n_files = len(re.findall(r"(?m)^diff --git ", diff))
    if n_files == 0:  # fall back to file headers
        n_files = sum(1 for ln in lines if ln.startswith("+++ "))
    n_hunks = sum(1 for ln in lines if ln.startswith("@@"))
    added = sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++"))
    deleted = sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---"))
    return {
        "n_files": max(n_files, 1),
        "n_hunks": n_hunks,
        "added": added,
        "deleted": deleted,
        "churn": added + deleted,
        "diff_chars": len(diff),
        "diff_lines": len(lines),
    }


def _text_len(x) -> int:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 0
    return len(str(x))


def _word_count(x) -> int:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 0
    return len(str(x).split())


def _n_lines(x) -> int:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 0
    return len(str(x).strip().split("\n"))


def build_difficulty(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    rows = []
    for _, r in df.iterrows():
        d = _diff_stats(r.get("git_diff"))
        # (1) diff size already in d
        # (2) human message length
        d["hm_chars"] = _text_len(r.get("HM"))
        d["hm_words"] = _word_count(r.get("HM"))
        d["hm_lines"] = _n_lines(r.get("HM"))
        d["hm_has_body"] = int(d["hm_lines"] > 1)
        # (3) context size
        ctx_total = 0
        for f in CONTEXT_FIELDS:
            n = _text_len(r.get(f))
            d[f"ctx_{f}"] = n
            ctx_total += n
        d["ctx_chars"] = ctx_total
        d["multi_file"] = int(str(r.get("Multi-files?")).strip().upper() == "Y")
        rows.append(d)

    feats = pd.DataFrame(rows, index=df.index)
    out = pd.concat([df[["commit", "project", "HM", "OMG", "AMG"]], feats], axis=1)

    # composite difficulty index = mean percentile-rank across the 3 pillars
    pillars = ["churn", "hm_chars", "ctx_chars"]
    pct = out[pillars].rank(pct=True)
    out["difficulty_index"] = pct.mean(axis=1)
    out["difficulty_quartile"] = pd.qcut(
        out["difficulty_index"], 4, labels=["Q1 (easy)", "Q2", "Q3", "Q4 (hard)"]
    )
    return out


if __name__ == "__main__":
    import os

    os.makedirs("out", exist_ok=True)
    path = "../omega/cmg_results/llama-3-8b-instruct-awq/FIDEX.csv"
    df = build_difficulty(path)
    df.to_csv("out/difficulty_8b.csv", index=False)
    print(f"built difficulty for {len(df)} commits -> out/difficulty_8b.csv\n")

    key = ["n_files", "n_hunks", "churn", "diff_chars", "hm_chars", "hm_words",
           "hm_lines", "ctx_chars"]
    desc = df[key].describe(percentiles=[0.25, 0.5, 0.75, 0.9]).round(1)
    print(desc.to_string())

    print("\n--- quick easy-commit tells ---")
    print(f"single-file commits:        {(df['multi_file']==0).mean()*100:.1f}%")
    print(f"<=1-line human messages:    {(df['hm_lines']<=1).mean()*100:.1f}%")
    print(f"human msg has NO body:      {(df['hm_has_body']==0).mean()*100:.1f}%")
    print(f"churn <= 10 lines:          {(df['churn']<=10).mean()*100:.1f}%")
    print(f"churn <= 20 lines:          {(df['churn']<=20).mean()*100:.1f}%")
    print(f"single hunk:                {(df['n_hunks']<=1).mean()*100:.1f}%")

    # parser sanity on the paper's one-line JarMojo example, if present
    jar = df[df["AMG"].astype(str).str.contains("JarMojo", na=False) |
             df["HM"].astype(str).str.contains("svn", na=False)]
    print(f"\n(JarMojo-like rows found for spot-check: {len(jar)})")
