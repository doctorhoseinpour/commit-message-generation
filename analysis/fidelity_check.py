"""Fidelity gate: reproduce the paper's headline automated numbers from the
released CSVs, so we know our metric pipeline matches theirs before trusting
any downstream analysis.

Paper Table III, OMEGA (Llama3-8B AWQ, FIDEX) vs OMG reference:
    BLEU 13.01 / METEOR 33.13 / ROUGE-L 30.85
README 70B refined-context (no diff aug) vs OMG: BLEU 14.19 / METEOR 36.44 / ROUGE-L 32.06
"""
import warnings

warnings.filterwarnings("ignore")
import pandas as pd

from metrics import corpus_metrics, valid_cm_mask

CASES = [
    ("OMEGA 8B FIDEX", "../omega/cmg_results/llama-3-8b-instruct-awq/FIDEX.csv",
     {"OMG": "paper: BLEU 13.01 / METEOR 33.13 / ROUGE-L 30.85"}),
    ("70B removed-comments (refined)", "../omega/cmg_results/Meta-Llama-3-70B-Instruct-AWQ/removed-comments-valid.csv",
     {"OMG": "readme refined ~ BLEU 14.19 / METEOR 36.44 / ROUGE-L 32.06"}),
]

for name, path, refs in CASES:
    df = pd.read_csv(path)
    mask = valid_cm_mask(df["AMG"])
    dff = df[mask & df["AMG"].notna()]
    print(f"\n=== {name} ===  rows={len(df)}  valid(AMG has colon)={mask.sum()}  used={len(dff)}")
    for ref_col, note in refs.items():
        m = corpus_metrics(dff["AMG"].tolist(), dff[ref_col].tolist())
        print(f"  AMG vs {ref_col}:  BLEU {m['BLEU']:.2f} | METEOR {m['METEOR']:.2f} | ROUGE-L {m['ROUGE-L']:.2f}")
        print(f"     ({note})")
    # also vs human
    mh = corpus_metrics(dff["AMG"].tolist(), dff["HM"].tolist())
    print(f"  AMG vs HM:   BLEU {mh['BLEU']:.2f} | METEOR {mh['METEOR']:.2f} | ROUGE-L {mh['ROUGE-L']:.2f}")

# Check what reference the stored per-row AMG_BLEU was computed against
print("\n=== stored AMG_BLEU column: which reference? (8B FIDEX, first 5 rows) ===")
df = pd.read_csv("../omega/cmg_results/llama-3-8b-instruct-awq/FIDEX.csv")
from metrics import row_metrics
for i in range(5):
    r = df.iloc[i]
    vs_omg = row_metrics(r["AMG"], r["OMG"])["BLEU"]
    vs_hm = row_metrics(r["AMG"], r["HM"])["BLEU"]
    print(f"  row{i}: stored AMG_BLEU={r['AMG_BLEU']:.2f} | recomputed vs OMG={vs_omg:.2f} | vs HM={vs_hm:.2f}")
