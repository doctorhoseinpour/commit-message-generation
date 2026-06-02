#!/usr/bin/env python3
"""
Reference-based automatic-metric comparison: is candidate B (OMEGA/SLM) or C (OMG/gpt-4o) more
similar to the human/agent commit message A?

Metric set = the FIDEX/OMEGA paper's automated metrics: BLEU, METEOR, ROUGE-L (paper text:
"BLEU, METEOR, and ROUGE-L to measure the similarity"). The FIDEX paper does NOT use B-Norm/CIDEr/
SBERT, so they are excluded here. Implementations are the recovered cmeval classes used UNCHANGED
(judge/cmeval/auto_metrics/metrics.py: BLEU, METEOR, ROUGEL — HF `evaluate` under the hood), i.e.
the exact code validated in the LLM-judge paper's Table 3.

IMPORTANT CAVEAT (LLM-judge paper, Tables 3-4): these reference-based metrics correlate POORLY with
human judgment — Spearman vs human What/Why: BLEU .08/.10, ROUGE-L .28/.07, METEOR .42/.20 — vs the
GPT-4 judge's .65/.78. METEOR is the least-weak; BLEU the weakest. Read METEOR as primary; BLEU and
ROUGE-L as supporting context, not verdicts. The validated comparison is the (pinned) LLM judge.

A = candidate_A (human/agent), B = candidate_B, C = candidate_C. Both files must share shas.
Scores reported on 0-1 AND ×100 (the FIDEX paper tabulates ×100). Output: per-commit + summary.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "judge"))
from cmeval.auto_metrics.metrics import BLEU, METEOR, ROUGEL

METRIC_ORDER = ["meteor", "bleu", "rouge_l"]   # METEOR first: it's the only non-weak one


def load(path, cand_key):
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["sha"]] = {"A": r.get("candidate_A") or "", "cand": r.get(cand_key) or ""}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", default="analysis/fidex/out/pilot_candidate_B.jsonl")
    ap.add_argument("--c", default="analysis/fidex/out/pilot_candidate_C.jsonl")
    ap.add_argument("--out", default="analysis/out/metrics_pilot.jsonl")
    args = ap.parse_args()

    B = load(args.b, "candidate_B")
    C = load(args.c, "candidate_C")
    shas = sorted(set(B) & set(C))
    if not shas:
        sys.exit("no shared shas between the two candidate files")
    print(f"comparing {len(shas)} commits  (B={Path(args.b).name}  C={Path(args.c).name})", file=sys.stderr)

    refs = [B[s]["A"] for s in shas]
    hypsB = [B[s]["cand"] for s in shas]
    hypsC = [C[s]["cand"] for s in shas]

    bleu, meteor, rouge = BLEU(), METEOR(), ROUGEL()
    # cmeval classes expose compute_per_example(references, predictions) -> list[float]
    scoresB = {
        "bleu": bleu.compute_per_example(refs, hypsB),
        "meteor": meteor.compute_per_example(refs, hypsB),
        "rouge_l": rouge.compute_per_example(refs, hypsB),
    }
    scoresC = {
        "bleu": bleu.compute_per_example(refs, hypsC),
        "meteor": meteor.compute_per_example(refs, hypsC),
        "rouge_l": rouge.compute_per_example(refs, hypsC),
    }

    # per-commit
    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        for i, s in enumerate(shas):
            f.write(json.dumps({
                "sha": s,
                "B": {m: scoresB[m][i] for m in METRIC_ORDER},
                "C": {m: scoresC[m][i] for m in METRIC_ORDER},
            }) + "\n")

    # aggregate
    n = len(shas)
    def mean(d, m): return sum(d[m]) / n
    summary = {"n": n, "metric_set": "FIDEX (BLEU, METEOR, ROUGE-L)",
               "impl": "cmeval (unchanged)",
               "caveat": "ref-based metrics weak vs human (BLEU .08/ROUGE-L .28/METEOR .42 What); "
                         "METEOR primary; LLM judge is the validated comparison",
               "metrics": {}}
    print("\n" + "=" * 70)
    print(f"FIDEX AUTO-METRICS — is B (OMEGA) or C (OMG) closer to human A?   N={n}")
    print("  (values ×100, as the FIDEX paper tabulates; METEOR is the only non-weak metric)")
    print("=" * 70)
    print(f"{'metric':<10}{'B (OMEGA)':>12}{'C (OMG)':>12}{'Δ(B−C)':>10}{'winner':>9}{'B/C/tie wins':>14}")
    for m in METRIC_ORDER:
        mb, mc = mean(scoresB, m), mean(scoresC, m)
        bw = sum(1 for i in range(n) if scoresB[m][i] > scoresC[m][i])
        cw = sum(1 for i in range(n) if scoresC[m][i] > scoresB[m][i])
        tie = n - bw - cw
        win = "B" if mb > mc else ("C" if mc > mb else "tie")
        star = " *" if m == "meteor" else ""
        summary["metrics"][m] = {"B_mean": mb, "C_mean": mc, "delta_B_minus_C": mb - mc,
                                 "winner": win, "B_wins": bw, "C_wins": cw, "ties": tie}
        print(f"{m:<10}{mb*100:>12.2f}{mc*100:>12.2f}{(mb-mc)*100:>10.2f}{win:>9}"
              f"{f'{bw}/{cw}/{tie}':>14}{star}")
    print("  * METEOR = primary (best human-correlation among these; still weak vs LLM judge)")

    (ROOT / "analysis/out/metrics_pilot_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nper-commit -> {outp}")
    print(f"summary    -> analysis/out/metrics_pilot_summary.json")


if __name__ == "__main__":
    main()
