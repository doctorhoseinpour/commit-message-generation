"""Per-commit complexity table for AIDev's curated subset.

Built from `pr_commit_details` (one row per changed file) grouped by commit `sha`,
joined to the agent's own commit message, PR/agent/merge metadata, repo language,
linked-issue presence, and task type. Column names are kept aligned to
`out/difficulty_8b.csv` (the 381-commit baseline) so the overlay in
aidev_overlay.py is apples-to-apples.

Complexity is computed from STRUCTURED columns (additions/deletions/filename),
not from parsing patch text -- this is robust even when GitHub omitted the patch
for large diffs. `_diff_stats` (the baseline parser) is reused only as a sanity
cross-check in aidev_overlay/spot-checks.

Output: out/difficulty_aidev.csv
"""
import os
import re
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from aidev_load import (load_commit_details_lean, load_commits, load_issues,
                        load_prs, load_repos, load_related_issues, load_task_type)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

# file classification by extension / path
CONFIG_EXTS = {"xml", "json", "yml", "yaml", "properties", "gradle", "toml", "ini",
               "cfg", "lock", "mod", "sum", "md", "rst", "txt", "csv", "sql"}


def _ext(fn: str) -> str:
    fn = str(fn)
    return fn.rsplit(".", 1)[-1].lower() if "." in fn else ""


def _is_test(fn: str) -> bool:
    fn = str(fn).lower()
    return ("test" in fn or "/it/" in fn or fn.endswith("it.java")) and fn.endswith(".java")


# explicit AI-attribution footers a commit message may carry. Per the AIDev paper
# (arXiv 2507.15003), only some agents leave one: Claude Code adds "Co-Authored-By: Claude"
# (can be disabled); OpenAI Codex provides NO attribution. So a False here does NOT mean
# "human-written" -- it means "no machine-verifiable AI marker in the message text".
_AI_FOOTER = re.compile(
    r"(?i)(co-?authored-by:.*(claude|copilot|cursor|devin|codex|chatgpt|openai))"
    r"|generated (with|by) \[?(claude|copilot|cursor|codex|chatgpt)"
    r"|🤖|noreply@anthropic\.com")


def _ai_footer(x) -> int:
    return 0 if x is None or (isinstance(x, float) and not isinstance(x, str)) else int(bool(_AI_FOOTER.search(str(x))))


def _word_count(x) -> int:
    return 0 if x is None or (isinstance(x, float) and np.isnan(x)) else len(str(x).split())


def _n_lines(x) -> int:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 0
    return len(str(x).strip().split("\n"))


def build_commit_difficulty() -> pd.DataFrame:
    det = load_commit_details_lean().copy()
    det["additions"] = det["additions"].fillna(0)
    det["deletions"] = det["deletions"].fillna(0)
    det["churn"] = det["additions"] + det["deletions"]
    det["is_java"] = det["filename"].astype(str).str.endswith(".java")
    det["ext"] = det["filename"].map(_ext)
    det["is_test"] = det["filename"].map(_is_test)
    det["is_config"] = det["ext"].isin(CONFIG_EXTS)
    det["jchurn"] = np.where(det["is_java"], det["churn"], 0)

    g = det.groupby("sha").agg(
        pr_id=("pr_id", "first"),
        n_files=("filename", "nunique"),
        n_java_files=("is_java", "sum"),
        n_test_files=("is_test", "sum"),
        n_config_files=("is_config", "sum"),
        added=("additions", "sum"),
        deleted=("deletions", "sum"),
        churn=("churn", "sum"),
        java_churn=("jchurn", "sum"),
        patch_present_frac=("patch_present", "mean"),
    ).reset_index()
    g["n_nonjava_files"] = g["n_files"] - g["n_java_files"]
    g["multi_file"] = (g["n_files"] > 1).astype(int)
    g["java_frac_files"] = g["n_java_files"] / g["n_files"]
    g["java_frac_churn"] = g["java_churn"] / g["churn"].replace(0, np.nan)
    g["touches_java"] = (g["n_java_files"] >= 1).astype(int)

    # candidate-A message (agent's own commit message) + author/committer for provenance
    commits = load_commits()[["sha", "message", "author", "committer"]].drop_duplicates("sha")
    g = g.merge(commits, on="sha", how="left")
    # provenance signal #2: was the commit made by a BOT account (Copilot / Devin) rather
    # than the human's account? (Codex/Cursor commit as the human -> this is False for them)
    def _is_bot(x):
        s = str(x).lower()
        return "[bot]" in s or s == "copilot" or "devin-ai-integration" in s
    g["committer_is_bot"] = ((g["committer"].map(_is_bot)) | (g["author"].map(_is_bot))).astype(int)
    g["msg_words"] = g["message"].map(_word_count)
    g["msg_lines"] = g["message"].map(_n_lines)
    g["msg_has_body"] = (g["msg_lines"] > 1).astype(int)
    # provenance: does the message itself carry an explicit AI-generation marker?
    g["has_ai_footer"] = g["message"].map(_ai_footer)

    # PR / agent / merge / repo metadata
    prs = load_prs()[["id", "agent", "state", "merged_at", "repo_id", "html_url", "body"]]
    prs = prs.rename(columns={"id": "pr_id", "body": "pr_body"})
    prs["merged"] = prs["merged_at"].notna()
    g = g.merge(prs.drop(columns=["merged_at"]), on="pr_id", how="left")

    repos = load_repos().rename(columns={"id": "repo_id", "language": "repo_lang",
                                         "license": "repo_license", "stars": "repo_stars",
                                         "full_name": "repo_full_name"})
    g = g.merge(repos[["repo_id", "repo_lang", "repo_license", "repo_stars", "repo_full_name"]],
                on="repo_id", how="left")

    # linked-issue presence (PR-level)
    rel = load_related_issues()
    pr_has_issue = rel.groupby("pr_id").size().rename("n_linked_issues")
    g = g.merge(pr_has_issue, on="pr_id", how="left")
    g["n_linked_issues"] = g["n_linked_issues"].fillna(0).astype(int)
    g["has_linked_issue"] = (g["n_linked_issues"] > 0).astype(int)

    # task type (PR-level)
    tt = load_task_type().rename(columns={"id": "pr_id", "type": "task_type"})
    g = g.merge(tt[["pr_id", "task_type"]].drop_duplicates("pr_id"), on="pr_id", how="left")

    return g


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    df = build_commit_difficulty()
    out_path = os.path.join(OUT, "difficulty_aidev.csv")
    df.to_csv(out_path, index=False)
    print(f"built per-commit difficulty for {len(df):,} commits -> {out_path}\n")

    key = ["n_files", "n_java_files", "churn", "java_churn", "added", "deleted", "msg_words"]
    print(df[key].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]).round(1).to_string())

    jt = df[df["touches_java"] == 1]
    print("\n--- Java-touching commits (the relevant universe) ---")
    print(f"commits touching >=1 java file: {len(jt):,}  "
          f"({df['touches_java'].mean()*100:.1f}% of all curated commits)")
    print(f"  median churn={jt['churn'].median():.0f}  median java_churn={jt['java_churn'].median():.0f}  "
          f"median files={jt['n_files'].median():.0f}")
    print(f"  java_churn>30:                 {(jt['java_churn']>30).sum():,}")
    print(f"  java_churn>30 & multi-file:    {((jt['java_churn']>30)&(jt['multi_file']==1)).sum():,}")
    print(f"  + merged:                      {((jt['java_churn']>30)&(jt['multi_file']==1)&jt['merged']).sum():,}")
    print(f"  + full patch present:          {((jt['java_churn']>30)&(jt['multi_file']==1)&jt['merged']&(jt['patch_present_frac']==1)).sum():,}")
