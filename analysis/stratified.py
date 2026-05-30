"""Step 4 (H2): does OMEGA's resemblance to GPT-4 (and to humans) depend on
commit difficulty? If parity is concentrated on the easy commits, similarity
should fall as difficulty rises.

Per-commit ROUGE-L / METEOR use the underlying libs directly on the SAME
normalization as metrics.py (rouge_score wraps what HF `rouge` averages; nltk
single_meteor_score is what HF `meteor` wraps) -> fast and faithful.
Per-bin headline numbers use the fidelity-validated corpus pipeline.
"""
import os
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nltk.translate.meteor_score import single_meteor_score
from rouge_score import rouge_scorer
from scipy import stats

from difficulty import build_difficulty
from metrics import corpus_metrics, normalize

os.makedirs("out", exist_ok=True)
df = build_difficulty("../omega/cmg_results/llama-3-8b-instruct-awq/FIDEX.csv")

_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def r_rougeL(pred, ref):
    return _scorer.score(normalize(ref), normalize(pred))["rougeL"].fmeasure * 100


def r_meteor(pred, ref):
    return single_meteor_score(normalize(ref).split(), normalize(pred).split()) * 100


PAIRS = {"AMG_OMG": ("AMG", "OMG"), "AMG_HM": ("AMG", "HM"), "OMG_HM": ("OMG", "HM")}
for name, (p, r) in PAIRS.items():
    df[f"{name}_rougeL"] = [r_rougeL(a, b) for a, b in zip(df[p], df[r])]
    df[f"{name}_meteor"] = [r_meteor(a, b) for a, b in zip(df[p], df[r])]

# ---------- Spearman: difficulty signal vs similarity ----------
print("=== Spearman correlation (per-commit): difficulty signal vs similarity ===")
print("    (negative => similarity falls as commits get harder)")
sig_cols = ["churn", "n_files", "hm_words", "ctx_chars", "difficulty_index"]
out_cols = ["AMG_OMG_meteor", "AMG_OMG_rougeL", "OMG_HM_meteor", "AMG_HM_meteor"]
hdr = "  %-16s " % "signal" + " ".join(f"{c:>16s}" for c in out_cols)
print(hdr)
for s in sig_cols:
    cells = []
    for o in out_cols:
        rho, p = stats.spearmanr(df[s], df[o])
        star = "*" if p < 0.05 else " "
        cells.append(f"{rho:+.2f}{star}(p{p:.2f})")
    print("  %-16s " % s + " ".join(f"{c:>16s}" for c in cells))

# ---------- Quartile-binned corpus metrics (headline: AMG vs OMG) ----------
print("\n=== AMG-vs-OMG corpus similarity by difficulty quartile (composite index) ===")
print("  quartile        n   churn(med)  BLEU   METEOR  ROUGE-L")
for q, g in df.groupby("difficulty_quartile", observed=True):
    m = corpus_metrics(g["AMG"].tolist(), g["OMG"].tolist())
    print(f"  {q:12s} {len(g):4d}   {g['churn'].median():6.1f}    "
          f"{m['BLEU']:5.2f}  {m['METEOR']:5.2f}   {m['ROUGE-L']:5.2f}")

# ---------- Churn-bin stratification (pure 'amount of change') ----------
print("\n=== AMG-vs-OMG corpus similarity by churn bin (lines changed) ===")
df["churn_bin"] = pd.cut(df["churn"], [0, 2, 5, 10, 100],
                         labels=["1-2", "3-5", "6-10", "11-30"])
print("  churn      n    BLEU   METEOR  ROUGE-L    | OMG-vs-HM METEOR")
for b, g in df.groupby("churn_bin", observed=True):
    m = corpus_metrics(g["AMG"].tolist(), g["OMG"].tolist())
    mh = corpus_metrics(g["OMG"].tolist(), g["HM"].tolist())
    print(f"  {str(b):8s} {len(g):4d}   {m['BLEU']:5.2f}  {m['METEOR']:5.2f}   "
          f"{m['ROUGE-L']:5.2f}     |  {mh['METEOR']:5.2f}")

# ---------- Mann-Whitney: easy Q1 vs hard Q4 (per-commit AMG-vs-OMG METEOR) ----------
q1 = df[df["difficulty_quartile"] == "Q1 (easy)"]["AMG_OMG_meteor"]
q4 = df[df["difficulty_quartile"] == "Q4 (hard)"]["AMG_OMG_meteor"]
U, p = stats.mannwhitneyu(q1, q4, alternative="two-sided")
print(f"\n=== Mann-Whitney AMG-vs-OMG METEOR, Q1(easy) vs Q4(hard) ===")
print(f"  Q1 median={q1.median():.1f}  Q4 median={q4.median():.1f}  U={U:.0f}  p={p:.3f}")

# ---------- figure ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
fig.suptitle("H2: does SLM-vs-GPT-4 similarity depend on commit difficulty?", fontsize=12)

ax = axes[0]
quarts = ["Q1 (easy)", "Q2", "Q3", "Q4 (hard)"]
met, rou = [], []
for q in quarts:
    g = df[df["difficulty_quartile"] == q]
    m = corpus_metrics(g["AMG"].tolist(), g["OMG"].tolist())
    met.append(m["METEOR"]); rou.append(m["ROUGE-L"])
ax.plot(quarts, met, "o-", color="#c0392b", lw=2, label="METEOR")
ax.plot(quarts, rou, "s-", color="#2980b9", lw=2, label="ROUGE-L")
ax.set_title("AMG↔OMG similarity by difficulty (composite index)")
ax.set_xlabel("difficulty quartile"); ax.set_ylabel("similarity to GPT-4"); ax.legend()
for x, v in zip(quarts, met):
    ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
for x, v in zip(quarts, rou):
    ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8)

ax = axes[1]
df.boxplot(column="AMG_OMG_meteor", by="difficulty_quartile", ax=ax, grid=False)
ax.set_title("Per-commit AMG↔OMG METEOR by difficulty quartile")
ax.set_xlabel("difficulty quartile"); ax.set_ylabel("METEOR (vs GPT-4)")
plt.suptitle("")
fig.suptitle("H2: does SLM-vs-GPT-4 similarity depend on commit difficulty?", fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("out/h2_stratified.png", dpi=130)
print("\nsaved figure -> out/h2_stratified.png")

df.to_csv("out/stratified_8b.csv", index=False)
