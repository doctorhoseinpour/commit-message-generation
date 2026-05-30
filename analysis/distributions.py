"""Step 3 (H1): is the benchmark skewed toward easy commits?

Characterizes the difficulty-signal distributions, checks for hard caps that
would indicate deliberate filtering, and writes a figure.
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

from difficulty import build_difficulty

os.makedirs("out", exist_ok=True)
df = build_difficulty("../omega/cmg_results/llama-3-8b-instruct-awq/FIDEX.csv")

# ---- newline-flattening check on HM (does hm_lines==1 reflect reality?) ----
raw = pd.read_csv("../omega/cmg_results/llama-3-8b-instruct-awq/FIDEX.csv")
hm_has_newline = raw["HM"].astype(str).str.contains("\n").mean() * 100
omg_has_newline = raw["OMG"].astype(str).str.contains("\n").mean() * 100
amg_has_newline = raw["AMG"].astype(str).str.contains("\n").mean() * 100
print("=== newline presence (sanity for hm_lines) ===")
print(f"  HM  contains newline: {hm_has_newline:.1f}%")
print(f"  OMG contains newline: {omg_has_newline:.1f}%")
print(f"  AMG contains newline: {amg_has_newline:.1f}%")

# ---- skewness of each signal ----
print("\n=== skewness (>0 => right-skewed toward small values being common) ===")
for c in ["churn", "added", "deleted", "n_files", "n_hunks", "hm_chars", "hm_words", "ctx_chars"]:
    print(f"  {c:12s}: skew={stats.skew(df[c]):5.2f}  median={df[c].median():7.1f}  max={df[c].max():7.1f}")

# ---- hard-cap diagnostics ----
print("\n=== churn upper tail (look for a pile-up at the max => a filter cap) ===")
print(df["churn"].value_counts().sort_index().tail(8).to_string())
print("\n=== n_files distribution ===")
print(df["n_files"].value_counts().sort_index().to_string())

# ---- headline 'easy' fractions ----
print("\n=== headline easy-commit fractions ===")
tells = {
    "single-file (<=1 file)": (df["n_files"] <= 1).mean(),
    "single-hunk": (df["n_hunks"] <= 1).mean(),
    "churn <= 5 lines": (df["churn"] <= 5).mean(),
    "churn <= 10 lines": (df["churn"] <= 10).mean(),
    "churn <= 20 lines": (df["churn"] <= 20).mean(),
    "human msg <= 10 words": (df["hm_words"] <= 10).mean(),
    "human msg <= 5 words": (df["hm_words"] <= 5).mean(),
}
for k, v in tells.items():
    print(f"  {k:28s}: {v*100:5.1f}%")

# ---- figure ----
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
fig.suptitle("OMEGA benchmark (381 Apache-Java commits): difficulty-signal distributions", fontsize=12)

ax = axes[0, 0]
ax.hist(df["churn"], bins=range(0, 32, 1), color="#c0392b", edgecolor="white")
ax.axvline(df["churn"].median(), color="k", ls="--", lw=1, label=f"median={df['churn'].median():.0f}")
ax.set_title("Diff size: lines changed (churn)")
ax.set_xlabel("added+deleted lines"); ax.set_ylabel("# commits"); ax.legend()

ax = axes[0, 1]
vc = df["n_files"].value_counts().sort_index()
ax.bar(vc.index.astype(str), vc.values, color="#2980b9", edgecolor="white")
ax.set_title("Diff size: files changed")
ax.set_xlabel("# files in commit"); ax.set_ylabel("# commits")

ax = axes[1, 0]
ax.hist(df["hm_words"], bins=range(0, 50, 2), color="#27ae60", edgecolor="white")
ax.axvline(df["hm_words"].median(), color="k", ls="--", lw=1, label=f"median={df['hm_words'].median():.0f}")
ax.set_title("Human commit message length")
ax.set_xlabel("# words in human message"); ax.set_ylabel("# commits"); ax.legend()

ax = axes[1, 1]
ax.hist(df["ctx_chars"], bins=30, color="#8e44ad", edgecolor="white")
ax.axvline(df["ctx_chars"].median(), color="k", ls="--", lw=1, label=f"median={df['ctx_chars'].median():.0f}")
ax.set_title("Context size fed to model")
ax.set_xlabel("context chars"); ax.set_ylabel("# commits"); ax.legend()

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("out/h1_distributions.png", dpi=130)
print("\nsaved figure -> out/h1_distributions.png")
