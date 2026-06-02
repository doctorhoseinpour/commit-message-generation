#!/usr/bin/env python3
"""Verify the tokenless reverse-patch reconstruction against the TRUE parent files.

Reference (truth)  = code_context_366_truth.jsonl  (built by build_code_context.py --all with a
                     GH_TOKEN: real parent SHA via API + real parent blob via raw.githubusercontent).
Under test         = code_context_366_full.jsonl   (reconstruct_before.py: before = reverse-apply diff).

Both use the SAME after-files and the SAME tree-sitter parser, so any difference isolates the
fidelity of the reconstructed BEFORE body -- which is exactly what feeds CMMS.

Compares the before_body of every MODIFIED method (joined on sha+file+name) and reports the
byte-exact match rate, plus added/deleted coverage and any methods present in one but not the other.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
TRUTH = ROOT / "analysis/context/out/code_context_366_truth.jsonl"
RECON = ROOT / "analysis/context/out/code_context_366_full.jsonl"

def load(p):
    d = {}
    for l in open(p):
        r = json.loads(l)
        for m in r["methods"]:
            d[(r["sha"], m["file"], m["name"])] = m
    return d

def norm(s):
    if s is None: return None
    return "\n".join(line.rstrip() for line in s.splitlines()).strip()

def kind(m):
    b, a = m.get("before_body"), m.get("after_body")
    return "modified" if (b and a) else ("added" if a else "deleted")

if not TRUTH.exists():
    sys.exit(f"missing {TRUTH} -- build it first (see runbook line printed by this script).")

T, R = load(TRUTH), load(RECON)
print(f"truth methods={len(T)}  reconstructed methods={len(R)}")

# focus on methods truth considers MODIFIED (these have a before_body that CMMS will summarize)
tmod = {k: m for k, m in T.items() if kind(m) == "modified"}
exact = stripeq = mismatch = missing = 0
examples = []
for k, tm in tmod.items():
    rm = R.get(k)
    if rm is None or not rm.get("before_body"):
        missing += 1
        if len(examples) < 5: examples.append(("MISSING", k))
        continue
    if tm["before_body"] == rm["before_body"]:
        exact += 1
    elif norm(tm["before_body"]) == norm(rm["before_body"]):
        stripeq += 1
    else:
        mismatch += 1
        if len(examples) < 5: examples.append(("MISMATCH", k))

n = len(tmod)
print(f"\nMODIFIED methods in truth: {n}")
print(f"  before_body byte-exact      : {exact}  ({100*exact/n:.1f}%)")
print(f"  match after whitespace-norm : {stripeq}  (cumulative {100*(exact+stripeq)/n:.1f}%)")
print(f"  MISMATCH (content differs)  : {mismatch}")
print(f"  MISSING (recon lacks before): {missing}")

# coverage of the method SETS overall
tk, rk = set(T), set(R)
print(f"\nset coverage: in both={len(tk&rk)}  truth-only={len(tk-rk)}  recon-only={len(rk-tk)}")
# kind agreement
agree = sum(1 for k in (tk & rk) if kind(T[k]) == kind(R[k]))
print(f"kind (modified/added/deleted) agreement on shared methods: {agree}/{len(tk&rk)}")

if examples:
    print("\nexamples to inspect:")
    for tag, k in examples:
        print(f"  [{tag}] {k[0][:8]} {k[1].split('/')[-1]} :: {k[2]}")
