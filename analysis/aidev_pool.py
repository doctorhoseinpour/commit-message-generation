"""Curation funnel for the 'harder-than-OMG' Java commit benchmark.

Reads out/difficulty_aidev.csv (from aidev_difficulty.py) and prints the surviving
commit count at each filter step, under TWO Java lenses:

  (1) repo-primary Java  -- commit lives in a repo whose primary language is Java
                            (closest to OMG's 32 Apache-Java projects; cleanest)
  (2) file-level Java    -- commit changes >=1 .java file in ANY repo
                            (FIDEX-appropriate; larger pool)

plus churn tiers, diff-recoverability, agent/issue/task-type coverage. This is the
empirical backbone of docs/findings/04-curation-plan.md. No data is written -- read only.
"""
import os
import warnings

warnings.filterwarnings("ignore")
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "out", "difficulty_aidev.csv")

JCHURN_MIN = 30  # above the 381 baseline's whole-set max churn (30)

# ---------------------------------------------------------------------------
# THE LOCKED CURATION RECIPE (see docs/findings/04-curation-plan.md)
#   a commit is in the benchmark iff:
#     touches >=1 .java file
#     churn > 30                 (more lines changed than OMG's LARGEST commit)
#     java is >= 90% of churn    ("Java-dominant"; the <=10% is docs/config tagalong)
#     merged                     (human-reviewed & accepted)
#     full diff present          (no GitHub large-patch omission -> usable as-is)
#     task_type != "docs"        (drop Javadoc/comment-only changes)
#     informative commit message (drop sign-off-only / "merge" / empty)
#   -> ~371 commits.
# ---------------------------------------------------------------------------
JAVA_FRAC_MIN = 0.90
CHURN_MIN = 30


def is_junk_msg(m) -> bool:
    """A non-informative candidate-A message: empty / sign-off-only / merge / bump."""
    f = str(m).strip().split("\n")[0].strip()
    return len(f) < 8 or f.lower().startswith(("signed-off-by", "merge", "bump", "revert"))


def curated_core(df: pd.DataFrame, java_frac=JAVA_FRAC_MIN, churn_min=CHURN_MIN) -> pd.DataFrame:
    """Apply the locked recipe to the per-commit table from aidev_difficulty.py."""
    d = df[(df.touches_java == 1) & (df.churn > churn_min) & df.merged.astype(bool)
           & (df.patch_present_frac == 1) & (df.task_type != "docs")
           & (df.java_frac_churn >= java_frac)].copy()
    return d[~d["message"].map(is_junk_msg)]


def funnel(df: pd.DataFrame, label: str):
    print(f"\n=== FUNNEL [{label}] ===")
    steps = [
        ("base (Java present)", df),
        (f"  java_churn > {JCHURN_MIN}", df[df.java_churn > JCHURN_MIN]),
        ("  + multi-file", df[(df.java_churn > JCHURN_MIN) & (df.multi_file == 1)]),
        ("  + >=2 java files", df[(df.java_churn > JCHURN_MIN) & (df.n_java_files >= 2)]),
        ("  + merged", df[(df.java_churn > JCHURN_MIN) & (df.multi_file == 1) & df.merged]),
        ("  + full diff present", df[(df.java_churn > JCHURN_MIN) & (df.multi_file == 1)
                                     & df.merged & (df.patch_present_frac == 1)]),
    ]
    for name, sub in steps:
        print(f"  {name:26s} N={len(sub):6,}")
    return df[(df.java_churn > JCHURN_MIN) & (df.multi_file == 1) & df.merged]


def tiers(core: pd.DataFrame, label: str):
    print(f"\n=== churn tiers [{label}: java_churn>{JCHURN_MIN} & multi-file & merged] ===")
    for lo in [30, 50, 100, 200, 500]:
        s = core[core.java_churn >= lo]
        if len(s):
            print(f"  java_churn>={lo:4d}: N={len(s):5,}  median files={int(s.n_files.median())}  "
                  f"median java_churn={int(s.java_churn.median())}  "
                  f"diff-present={ (s.patch_present_frac==1).mean()*100:4.0f}%")
        else:
            print(f"  java_churn>={lo:4d}: N=0")


def coverage(core: pd.DataFrame, label: str):
    print(f"\n=== coverage of the core [{label}] (N={len(core):,}) ===")
    print(f"  has linked issue:   {core.has_linked_issue.mean()*100:4.1f}%")
    print(f"  msg has body:       {core.msg_has_body.mean()*100:4.1f}%")
    print(f"  full diff present:  {(core.patch_present_frac==1).mean()*100:4.1f}%  "
          f"(need cloning: {(core.patch_present_frac<1).sum()})")
    print("  agent mix:")
    print(core.agent.value_counts().to_string().replace("\n", "\n    "))
    print("  task-type mix (top):")
    print(core.task_type.value_counts().head(6).to_string().replace("\n", "\n    "))


if __name__ == "__main__":
    df = pd.read_csv(CSV)
    print(f"loaded {len(df):,} curated commits from {os.path.basename(CSV)}")

    repo_java = df[df.repo_lang == "Java"].copy()
    file_java = df[df.touches_java == 1].copy()
    print(f"\nrepo-primary Java commits: {len(repo_java):,}   file-level Java commits: {len(file_java):,}")

    core_repo = funnel(repo_java, "repo-primary Java")
    core_file = funnel(file_java, "file-level Java")

    tiers(core_repo, "repo-primary")
    tiers(core_file, "file-level")

    coverage(core_repo, "repo-primary core")
    coverage(core_file, "file-level core")

    # ---- the LOCKED recipe ----
    core = curated_core(df)
    t = core.repo_full_name.value_counts()
    capped = core.groupby("repo_full_name").head(15)
    print(f"\n=== LOCKED RECIPE [Java>={JAVA_FRAC_MIN*100:.0f}% churn, churn>{CHURN_MIN}, merged, "
          f"diff-present, non-docs, informative msg] ===")
    print(f"  N = {len(core)}   repos = {core.repo_full_name.nunique()}   "
          f"median churn = {core.churn.median():.0f}   median files = {core.n_files.median():.0f}")
    print(f"  100% Java (no aux files): {(core.n_nonjava_files==0).sum()}   "
          f"with <=10% aux files: {(core.n_nonjava_files>0).sum()}")
    print(f"  top repo: {t.index[0]} ({t.iloc[0]/len(core)*100:.0f}%); top-3 = {t.head(3).sum()/len(core)*100:.0f}%; "
          f"per-repo cap@15 -> N={len(capped)}")
    print("  churn tiers:", {f">={l}": int((core.churn >= l).sum()) for l in [30, 50, 100, 200]})
    print("  task types:", core.task_type.value_counts().to_dict())
    print("  agents:", core.agent.value_counts().to_dict())
    # provenance: how machine-attributable is each candidate-A message as AI-authored?
    #   signal 1 = AI footer in the message (Claude);  signal 2 = bot committer (Copilot/Devin)
    if "has_ai_footer" in core and "committer_is_bot" in core:
        attrib = (core.has_ai_footer.astype(bool) | core.committer_is_bot.astype(bool))
        print(f"  machine-attributable AI authorship: {int(attrib.sum())}/{len(core)} ({attrib.mean()*100:.0f}%)")
        print(f"    - msg AI footer (Claude):  {int(core.has_ai_footer.sum())}")
        print(f"    - bot committer (Copilot/Devin): {int(core.committer_is_bot.sum())}")
        print(f"    - NEITHER (Codex/Cursor: human acct, no marker -> UNVERIFIED): {int((~attrib).sum())} ({(~attrib).mean()*100:.0f}%)")
