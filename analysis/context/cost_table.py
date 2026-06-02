#!/usr/bin/env python3
"""Recompute OMEGA/OMG summary-generation CALL COST on the 366 complex-commit benchmark,
using the VERIFIED per-method call counts (handoff §4):

  Multi-intent method summarization = 5 separate 10-shot LLM calls per method (one per aspect:
  What / Why / How-to-use / How-it-is-done / Property). Confirmed in omega/CMG/code_summarizer.py.

  Per MODIFIED method:  MMS (OMG / candidate C) = 10 calls (5 before + 5 after)
                        CMMS (OMEGA / candidate B) = 6 calls (5 before + 1 change-step)
  Per ADDED- or DELETED-only method: 5 calls (one side only), both pipelines.
  Per changed class: ~1 call (class-functionality summary), both pipelines.

Method/class COUNTS come from analysis/context/out/code_context_366.jsonl (estimate mode:
after-side only, so it slightly UNDERcounts -- misses delete-only methods -> cost is conservative).
The MODIFIED-vs-added/deleted split is measured from the pilot-24 full before/after file
(code_context.jsonl) and applied to the 366 counts.

Outputs a table to stdout and writes analysis/out/cost_table.json.
"""
import json, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CTX366 = ROOT / "analysis/context/out/code_context_366.jsonl"
PILOT  = ROOT / "analysis/context/out/code_context.jsonl"
BENCH  = ROOT / "data/aidev/build/curated_benchmark.jsonl"
OUT    = ROOT / "analysis/out/cost_table.json"

def load_jsonl(p):
    return [json.loads(l) for l in open(p)]

# ---- 1. modified fraction from the pilot-24 full before/after data ------------------
pilot = load_jsonl(PILOT)
mod = add = dele = 0
for r in pilot:
    for m in r["methods"]:
        b, a = m.get("before_body"), m.get("after_body")
        if b and a:   mod  += 1
        elif a:       add  += 1
        else:         dele += 1
tot_pm = mod + add + dele
p_mod = mod / tot_pm if tot_pm else 0.0
print(f"# pilot-24 method classification: modified={mod} added={add} deleted={dele} "
      f"(total {tot_pm}) -> modified fraction p_mod = {p_mod:.3f}")

# ---- 2. per-commit counts (366) + tier/churn join -----------------------------------
ctx = {r["sha"]: r for r in load_jsonl(CTX366)}
bench = {r["sha"]: r for r in load_jsonl(BENCH)}

def calls(M, K, p):
    """(B_cmms, C_mms) total summary calls for M changed methods, K classes, modified-frac p."""
    n_mod, n_oth = p * M, (1 - p) * M
    B = 6 * n_mod + 5 * n_oth + K     # CMMS
    C = 10 * n_mod + 5 * n_oth + K    # MMS
    return B, C

rows = []
for sha, c in ctx.items():
    M, K = c["n_changed_methods"], c["n_changed_classes"]
    b = bench.get(sha, {})
    tier = (b.get("tier") or "?").split()[0]   # "T2 substantial" -> "T2"
    B_mix, C_mix = calls(M, K, p_mod)
    # bounds: all methods modified (max) vs all single-sided (min)
    B_hi, C_hi = calls(M, K, 1.0)
    B_lo, C_lo = calls(M, K, 0.0)   # == 5M+K for both
    rows.append(dict(sha=sha, tier=tier, M=M, K=K, churn=b.get("churn"),
                     B_mix=B_mix, C_mix=C_mix, B_hi=B_hi, C_hi=C_hi, lo=B_lo))

def pct(xs, q):
    xs = sorted(xs); k = (len(xs) - 1) * q
    f = int(k); import math
    return xs[f] if f + 1 >= len(xs) else xs[f] + (k - f) * (xs[f + 1] - xs[f])

def stats(xs):
    return dict(median=round(st.median(xs), 1), p75=round(pct(xs, .75), 1),
                p90=round(pct(xs, .90), 1), p95=round(pct(xs, .95), 1),
                p99=round(pct(xs, .99), 1), max=round(max(xs), 1),
                mean=round(st.mean(xs), 1), total=round(sum(xs)))

def show(label, xs):
    s = stats(xs)
    print(f"  {label:<22} median {s['median']:>7}  p75 {s['p75']:>7}  p90 {s['p90']:>7}  "
          f"p95 {s['p95']:>8}  p99 {s['p99']:>8}  max {s['max']:>9}  | mean {s['mean']:>7}  total {s['total']:>8}")
    return s

print(f"\n# N={len(rows)} commits.  Changed methods/commit and classes/commit:")
show("methods (M)", [r["M"] for r in rows])
show("classes (K)", [r["K"] for r in rows])

print(f"\n# SUMMARY-GENERATION CALLS PER COMMIT  (realistic mix, p_mod={p_mod:.2f})")
B_mix = show("B  CMMS (OMEGA)", [r["B_mix"] for r in rows])
C_mix = show("C  MMS  (OMG/GPT-4)", [r["C_mix"] for r in rows])

print(f"\n# CALLS PER COMMIT -- bounds")
show("B  all-modified (hi)", [r["B_hi"] for r in rows])
show("C  all-modified (hi)", [r["C_hi"] for r in rows])
show("both single-sided(lo)", [r["lo"] for r in rows])

print(f"\n# BY TIER (realistic mix) -- median / p95 / max calls, n commits")
tiers = sorted({r["tier"] for r in rows})
tier_out = {}
for t in tiers:
    sub = [r for r in rows if r["tier"] == t]
    Bs = [r["B_mix"] for r in sub]; Cs = [r["C_mix"] for r in sub]
    Ms = [r["M"] for r in sub]
    print(f"  {t:<4} n={len(sub):>3}  M_med={st.median(Ms):>4.0f}  "
          f"B(CMMS) med {st.median(Bs):>6.0f} / p95 {pct(Bs,.95):>7.0f} / max {max(Bs):>7.0f}   "
          f"C(MMS) med {st.median(Cs):>6.0f} / p95 {pct(Cs,.95):>7.0f} / max {max(Cs):>8.0f}")
    tier_out[t] = dict(n=len(sub), M_median=st.median(Ms),
                       B_median=st.median(Bs), B_p95=pct(Bs,.95), B_max=max(Bs),
                       C_median=st.median(Cs), C_p95=pct(Cs,.95), C_max=max(Cs))

# ---- 3. totals & OMEGA-framing factor ----------------------------------------------
totB = sum(r["B_mix"] for r in rows); totC = sum(r["C_mix"] for r in rows)
print(f"\n# TOTALS over {len(rows)} commits:  B(CMMS) {totB:,.0f} calls   C(MMS) {totC:,.0f} calls")
print(f"  vs OMEGA's stated 12 calls/commit:  C is {totC/len(rows)/12:.1f}x   B is {totB/len(rows)/12:.1f}x  (avg/commit)")

# ---- 4. wall-clock TIME (assumptions stated; local Llama-8B 10-shot summary call) ---
SEQ_S = 2.5          # seconds per summary call, sequential (10-shot prompt, ~0.3kt out, 4090)
CONC  = 64           # batched concurrency against vLLM
print(f"\n# TIME for candidate C summaries over {len(rows)} commits  (assume {SEQ_S}s/call seq, {CONC}x batched)")
seq_h = totC * SEQ_S / 3600
bat_h = totC * SEQ_S / CONC / 3600
print(f"  sequential ~= {seq_h:,.1f} h   batched(~{CONC}x) ~= {bat_h:,.1f} h ({bat_h*60:,.0f} min)")

OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(dict(p_mod=p_mod, n=len(rows),
               per_commit=dict(B_CMMS=B_mix, C_MMS=C_mix),
               by_tier=tier_out, totals=dict(B=totB, C=totC),
               assumptions=dict(seq_s_per_call=SEQ_S, batched_conc=CONC)),
          open(OUT, "w"), indent=2)
print(f"\nwrote {OUT}")
