"""Overlay AIDev complexity against the 381 OMG/FIDEX baseline -> the 'how much harder' evidence.

Produces:
  * a language-distribution summary (repo-primary vs file-level Java),
  * out/aidev_vs_381.png : churn + files distributions, AIDev Java pool vs the 381,
  * a 'how much harder' table (medians/percentiles, fraction above the 381 envelope,
    Mann-Whitney U + rank-biserial effect size).

Baseline = out/difficulty_8b.csv (381 Apache-Java commits; churn is whole-commit and,
since they are Java-only, equals Java churn). AIDev side uses `java_churn` for the
apples-to-apples Java-lines comparison, and `churn`/`n_files` for the overall picture.
"""
import os
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from aidev_pool import curated_core

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
JCHURN_MIN = 30


def rank_biserial(a, b):
    """Effect size from Mann-Whitney: r = 2*U/(n1*n2) - 1, in [-1,1]."""
    u, _ = stats.mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u / (len(a) * len(b)) - 1


def describe(name, s):
    s = pd.Series(s).dropna()
    return {
        "cohort": name, "n": len(s), "median": np.median(s),
        "p75": np.percentile(s, 75), "p90": np.percentile(s, 90),
        "p95": np.percentile(s, 95), "max": s.max(),
    }


if __name__ == "__main__":
    base = pd.read_csv(os.path.join(OUT, "difficulty_8b.csv"))     # 381
    ad = pd.read_csv(os.path.join(OUT, "difficulty_aidev.csv"))    # 86,315

    file_java = ad[ad.touches_java == 1]
    core = curated_core(ad)   # the locked recipe (~366): Java>=90%, churn>30, merged, non-docs, informative

    # ---- language distribution ----
    print("=== language distribution (curated subset) ===")
    print(f"  curated commits total:        {len(ad):,}")
    print(f"  repo-primary-Java commits:    {(ad.repo_lang=='Java').sum():,} "
          f"({(ad.repo_lang=='Java').mean()*100:.1f}%)")
    print(f"  commits touching >=1 .java:   {len(file_java):,} ({(ad.touches_java==1).mean()*100:.1f}%)")
    print("  top repo languages by commit:")
    print(ad.repo_lang.value_counts().head(8).to_string().replace("\n", "\n    "))

    # ---- how-much-harder table (total churn = changed lines; the 381 are Java-only so their
    #      churn already equals Java churn -- apples-to-apples) ----
    print("\n=== how much harder (churn = total changed lines) ===")
    rows = [
        describe("381 baseline", base.churn),
        describe("AIDev Java-touching", file_java.churn),
        describe("AIDev curated CORE", core.churn),
    ]
    tbl = pd.DataFrame(rows).set_index("cohort").round(1)
    print(tbl.to_string())

    print("\n=== files changed ===")
    frows = [describe("381 baseline", base.n_files),
             describe("AIDev Java-touching", file_java.n_files),
             describe("AIDev curated CORE", core.n_files)]
    print(pd.DataFrame(frows).set_index("cohort").round(1).to_string())

    print("\n=== fraction of AIDev above the 381 envelope ===")
    bmax, bp90 = base.churn.max(), np.percentile(base.churn, 90)
    print(f"  381 churn: median={base.churn.median():.0f}, p90={bp90:.0f}, max={bmax:.0f}, single-file={ (base.n_files<=1).mean()*100:.0f}%")
    print(f"  file-level Java pool above 381 max ({bmax:.0f}): {(file_java.churn>bmax).mean()*100:.1f}%")
    print(f"  CORE above 381 max ({bmax:.0f}):                {(core.churn>bmax).mean()*100:.0f}% (churn>30 filter); median churn={core.churn.median():.0f} (= {core.churn.median()/base.churn.median():.0f}x the 381 median)")
    print(f"  CORE multi-file:                               {(core.n_files>1).mean()*100:.0f}% (vs {(base.n_files>1).mean()*100:.0f}% in 381)")
    print(f"  CORE Java share of churn (median):             {core.java_frac_churn.median()*100:.0f}%")

    # ---- significance + effect size: 381 vs CORE (total churn) ----
    u, p = stats.mannwhitneyu(core.churn, base.churn, alternative="greater")
    rb = rank_biserial(core.churn, base.churn)
    print(f"\nMann-Whitney CORE>381 (churn): U={u:.0f}, p={p:.2e}, rank-biserial={rb:+.2f}")

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.suptitle("AIDev Java commits vs the 381 OMG/FIDEX baseline", fontsize=12)

    ax = axes[0]
    for name, s, c in [("381 baseline", base.churn, "#7f8c8d"),
                       ("AIDev Java-touching", file_java.churn, "#2980b9"),
                       ("AIDev curated CORE", core.churn, "#c0392b")]:
        x = np.sort(np.clip(s.values, 1, None))
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", label=f"{name} (n={len(x)}, med={np.median(s):.0f})", color=c, lw=2)
    ax.axvline(base.churn.max(), color="k", ls=":", lw=1)
    ax.text(base.churn.max() * 1.05, 0.05, "381 max=30", rotation=90, fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("lines changed (log)"); ax.set_ylabel("ECDF")
    ax.set_title("Diff size (churn)"); ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    bins = [1, 2, 3, 4, 6, 11, 21, 51, 1000]
    labels = ["1", "2", "3", "4-5", "6-10", "11-20", "21-50", "50+"]
    for name, s, c in [("381 baseline", base.n_files, "#7f8c8d"),
                       ("AIDev curated CORE", core.n_files, "#c0392b")]:
        h, _ = np.histogram(s, bins=bins)
        ax.plot(labels, h / h.sum() * 100, marker="o", label=name, color=c, lw=2)
    ax.set_xlabel("# files changed"); ax.set_ylabel("% of commits")
    ax.set_title("Files per commit"); ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = os.path.join(OUT, "aidev_vs_381.png")
    plt.savefig(fig_path, dpi=130)
    print(f"\nsaved figure -> {fig_path}")
