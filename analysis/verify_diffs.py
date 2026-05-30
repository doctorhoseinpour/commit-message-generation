"""Verify (1) my own difficulty calcs are precise & internally consistent, and
(2) whether the stored `git_diff` is the FULL commit or a reduced (e.g. Java-only)
subset, by comparing against the real GitHub commit via the API.
"""
import json
import re
import sys
import time
import urllib.request
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from difficulty import _diff_stats, build_difficulty

FIDEX = "../omega/cmg_results/llama-3-8b-instruct-awq/FIDEX.csv"
raw = pd.read_csv(FIDEX)

# ---------------------------------------------------------------- (1) precision
print("=" * 78)
print("(1) PRECISION / INTERNAL-CONSISTENCY CHECKS")
print("=" * 78)
df = build_difficulty(FIDEX)
print(f"rows: {len(df)}  | git_diff NaN/empty: "
      f"{raw['git_diff'].isna().sum()} / {(raw['git_diff'].astype(str).str.len()==0).sum()}")
print(f"churn: mean={df.churn.mean():.2f} median={df.churn.median():.1f} "
      f"max={df.churn.max()} | >20 lines: {(df.churn>20).sum()} commits | >30: {(df.churn>30).sum()}")
print(f"hm_words: median={df.hm_words.median():.1f} max={df.hm_words.max()}")

# does THEIR Multi-files? flag agree with MY parsed file count?
ct = pd.crosstab(raw["Multi-files?"].fillna("(blank/single)"), df["n_files"])
print("\nTheir 'Multi-files?' flag  vs  my parsed n_files:")
print(ct.to_string())
agree = ((raw["Multi-files?"].fillna("N").str.upper().eq("Y")) == (df["n_files"] > 1))
print(f"agreement (their multi-file flag == my n_files>1): {agree.mean()*100:.1f}%")

# show one raw diff so we can see the stored format
print("\n--- a raw stored git_diff (smallest, for format check) ---")
print(raw.loc[df.churn.idxmin(), "git_diff"][:600])

# ---------------------------------------------------------- (2) GitHub compare
print("\n" + "=" * 78)
print("(2) STORED git_diff  vs  REAL GitHub commit (full diff)")
print("=" * 78)


def gh_commit(owner_repo, sha):
    url = f"https://api.github.com/repos/{owner_repo}/commits/{sha}"
    req = urllib.request.Request(url, headers={
        "User-Agent": "diff-audit", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def parse_url(u):
    m = re.search(r"github\.com/([^/]+/[^/]+)/commit/([0-9a-f]+)", str(u))
    return (m.group(1), m.group(2)) if m else (None, None)


# sample: the 8 largest stored-churn commits + 4 spread across the range
idx = list(df.nlargest(8, "churn").index) + list(
    df.sort_values("churn").iloc[[40, 150, 250, 350]].index)
rows = []
for i in idx:
    owner_repo, sha = parse_url(raw.loc[i, "commit_url"])
    stored = _diff_stats(raw.loc[i, "git_diff"])
    rec = {"project": owner_repo, "sha": (sha or "")[:9],
           "stored_churn": stored["churn"], "stored_files": stored["n_files"]}
    try:
        c = gh_commit(owner_repo, sha)
        files = c.get("files", [])
        jf = [f for f in files if str(f.get("filename", "")).endswith(".java")]
        rec["real_files"] = len(files)
        rec["real_java_files"] = len(jf)
        rec["real_total_churn"] = c.get("stats", {}).get("total", np.nan)
        rec["real_java_churn"] = int(sum(f.get("additions", 0) + f.get("deletions", 0) for f in jf))
        rec["nonjava"] = [f.get("filename") for f in files if not str(f.get("filename","")).endswith(".java")][:3]
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:60]}"
    rows.append(rec)
    time.sleep(0.3)

res = pd.DataFrame(rows)
pd.set_option("display.width", 200, "display.max_columns", 20)
print(res.to_string(index=False))

if "real_total_churn" in res and res["real_total_churn"].notna().any():
    ok = res.dropna(subset=["real_total_churn"])
    print("\n--- comparison summary ---")
    print(f"stored_churn ≈ real_TOTAL_churn?  match within ±2 lines: "
          f"{(abs(ok.stored_churn-ok.real_total_churn)<=2).mean()*100:.0f}% of sampled")
    print(f"stored_churn ≈ real_JAVA_churn?   match within ±2 lines: "
          f"{(abs(ok.stored_churn-ok.real_java_churn)<=2).mean()*100:.0f}% of sampled")
    print(f"commits whose REAL diff touches non-Java files: "
          f"{(ok.real_files>ok.real_java_files).sum()} of {len(ok)}")
