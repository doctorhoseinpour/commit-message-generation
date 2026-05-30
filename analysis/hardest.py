"""Zoom into the HARDEST commits: how do OMEGA (AMG/FIDEX) and GPT-4 (OMG) score,
measured against a common yardstick (the human message HM)?

Question: are they similar to GPT-4 when easy, but does OMEGA fall *behind* GPT-4
(vs the human truth) when commits get complex?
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
def r_meteor(p, r):
    return single_meteor_score(normalize(r).split(), normalize(p).split()) * 100
def r_rouge(p, r):
    return _scorer.score(normalize(r), normalize(p))["rougeL"].fmeasure * 100

# per-commit similarity vs the common human yardstick + vs each other
df["AMG_vs_HM"]  = [r_meteor(a, h) for a, h in zip(df.AMG, df.HM)]   # OMEGA  -> human
df["OMG_vs_HM"]  = [r_meteor(o, h) for o, h in zip(df.OMG, df.HM)]   # GPT-4  -> human
df["AMG_vs_OMG"] = [r_meteor(a, o) for a, o in zip(df.AMG, df.OMG)]  # OMEGA  -> GPT-4


def subset_report(name, sub):
    n = len(sub)
    ao = corpus_metrics(sub.AMG.tolist(), sub.OMG.tolist())   # OMEGA resembles GPT-4
    ah = corpus_metrics(sub.AMG.tolist(), sub.HM.tolist())    # OMEGA vs human
    oh = corpus_metrics(sub.OMG.tolist(), sub.HM.tolist())    # GPT-4 vs human
    # per-commit head-to-head vs human (who is more human-like, more often?)
    gpt_more_humanlike = (sub.OMG_vs_HM > sub.AMG_vs_HM).mean() * 100
    omega_more_humanlike = (sub.AMG_vs_HM > sub.OMG_vs_HM).mean() * 100
    print(f"\n### {name}  (n={n}, median churn={sub.churn.median():.0f}, "
          f"median files={sub.n_files.median():.0f})")
    print(f"  OMEGA  resembles GPT-4 (AMG↔OMG):  BLEU {ao['BLEU']:5.2f} | METEOR {ao['METEOR']:5.2f} | ROUGE-L {ao['ROUGE-L']:5.2f}")
    print(f"  OMEGA  vs human       (AMG↔HM):    BLEU {ah['BLEU']:5.2f} | METEOR {ah['METEOR']:5.2f} | ROUGE-L {ah['ROUGE-L']:5.2f}")
    print(f"  GPT-4  vs human       (OMG↔HM):    BLEU {oh['BLEU']:5.2f} | METEOR {oh['METEOR']:5.2f} | ROUGE-L {oh['ROUGE-L']:5.2f}")
    print(f"  head-to-head vs human: GPT-4 more human-like in {gpt_more_humanlike:.0f}% of commits | OMEGA in {omega_more_humanlike:.0f}%")
    return dict(name=name, n=n, AMG_OMG=ao["METEOR"], AMG_HM=ah["METEOR"], OMG_HM=oh["METEOR"],
                gpt_win=gpt_more_humanlike, omega_win=omega_more_humanlike)


print("=" * 78)
print("EASIEST vs HARDEST (composite difficulty quartiles)")
print("=" * 78)
rows = []
rows.append(subset_report("EASIEST 25% (Q1)", df[df.difficulty_quartile == "Q1 (easy)"]))
rows.append(subset_report("HARDEST 25% (Q4)", df[df.difficulty_quartile == "Q4 (hard)"]))

print("\n" + "=" * 78)
print("HARDEST by each individual axis (top 25 commits)")
print("=" * 78)
subset_report("Top-25 by lines changed (churn)", df.nlargest(25, "churn"))
subset_report("Top-25 by diff size (chars)", df.nlargest(25, "diff_chars"))
subset_report("All multi-file commits (>1 file)", df[df.n_files > 1])

# ---- gap test: does GPT-4's human-likeness edge widen on hard commits? ----
print("\n" + "=" * 78)
easy = df[df.difficulty_quartile == "Q1 (easy)"]
hard = df[df.difficulty_quartile == "Q4 (hard)"]
gap_easy = (easy.OMG_vs_HM - easy.AMG_vs_HM)
gap_hard = (hard.OMG_vs_HM - hard.AMG_vs_HM)
U, p = stats.mannwhitneyu(gap_hard, gap_easy, alternative="greater")
print(f"(GPT-4 minus OMEGA) human-likeness gap:  easy median={gap_easy.median():+.2f}  "
      f"hard median={gap_hard.median():+.2f}")
print(f"Mann-Whitney (gap larger on hard?): U={U:.0f}, p={p:.3f}")
rho, pr = stats.spearmanr(df.difficulty_index, df.OMG_vs_HM - df.AMG_vs_HM)
print(f"Spearman(difficulty, GPT-4_minus_OMEGA human-likeness) = {rho:+.3f} (p={pr:.3f})")

# ---- concrete hardest examples ----
print("\n" + "=" * 78)
print("CONCRETE HARDEST COMMITS (top 4 by churn)")
print("=" * 78)
for _, r in df.nlargest(4, "churn").iterrows():
    print(f"\n[{r.project}] churn={r.churn} files={r.n_files}  "
          f"(OMEGA→human METEOR={r.AMG_vs_HM:.1f}, GPT-4→human METEOR={r.OMG_vs_HM:.1f})")
    print(f"  HUMAN : {str(r.HM)[:140]}")
    print(f"  GPT-4 : {str(r.OMG)[:140]}")
    print(f"  OMEGA : {str(r.AMG)[:140]}")

# ---- figure: easiest vs hardest, OMEGA vs GPT-4 against the human yardstick ----
fig, ax = plt.subplots(figsize=(7.5, 4.6))
groups = ["EASIEST 25%", "HARDEST 25%"]
amg_hm = [rows[0]["AMG_HM"], rows[1]["AMG_HM"]]
omg_hm = [rows[0]["OMG_HM"], rows[1]["OMG_HM"]]
x = np.arange(2); w = 0.36
ax.bar(x - w / 2, amg_hm, w, label="OMEGA (8B) vs human", color="#c0392b")
ax.bar(x + w / 2, omg_hm, w, label="GPT-4 vs human", color="#2980b9")
for i in range(2):
    ax.text(i - w / 2, amg_hm[i] + 0.2, f"{amg_hm[i]:.1f}", ha="center", fontsize=9)
    ax.text(i + w / 2, omg_hm[i] + 0.2, f"{omg_hm[i]:.1f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(groups)
ax.set_ylabel("METEOR vs human message")
ax.set_title("Who writes more human-like messages — and does GPT-4 pull ahead when it's hard?")
ax.legend()
plt.tight_layout()
plt.savefig("out/h3_hardest_vs_human.png", dpi=130)
print("\nsaved figure -> out/h3_hardest_vs_human.png")
