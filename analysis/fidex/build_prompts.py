#!/usr/bin/env python3
"""Build the FULL OMEGA (B) final-generation prompts for all 366 with REAL context and measure them.

Context per commit (B / OMEGA):
  git_diff = (bundled-truncated raw diff) + FIDEX explanation (generated inline on the kept diff)
  changed_method_summaries  = CMMS blob, restricted to kept files
  changed_class_functionality_summary = class summaries, restricted to kept files
  associated_issues / associated_pull_requests = from records ; changed_files_importance = fallback

Truncation = bundled per-file: each changed file's (diff hunks + its method summaries + its class
summary) is one unit; keep the biggest-change files until the budget fills, drop the rest (diff AND
summaries together), mark the omission. Two constraints for B: total prompt <= window, and the kept
DIFF alone <= the FIDEX-explain-call limit (the explain call sees diff + a ~equal-size narrative).

Needs the SLM server up (FIDEX explanations: 1 call/commit). Output: out/prompts_omega.jsonl + stats.
"""
import argparse, json, re, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fidex_runner as F
from openai import OpenAI

nt = F._nt
ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/aidev/build/curated_benchmark.jsonl"
OUTDIR = HERE / "out"
W = 16384
GEN = 500
FIDEX_RESERVE = 1000
EXPLAIN_CAP = (W - FIDEX_RESERVE - 700) // 2     # diff + ~equal narrative + instr + output <= W

SYS = nt(F.SYSTEM_MSG)
SCAFF = nt(F.USER_PROMPT_TMPL.format(git_diff="", changed_files_importance="", changed_method_summaries="",
    changed_class_functionality_summary="", associated_issues="", associated_pull_requests=""))

def _load(p): return {json.loads(l)["sha"]: json.loads(l) for l in open(p)}

def dfile(h0):
    m = re.match(r'diff --git "?a/(.+?)"? "?b/(.+?)"?\s*$', h0)
    return m.group(2) if m else h0

def split_methods(blob):
    parts = re.split(r'(?=Method .+? is (?:modified|newly added|deleted) by this git diff)', blob)
    secs = []
    for p in parts[1:]:
        m = re.match(r'Method (.+?) is ', p)
        secs.append((m.group(1) if m else "?", p))
    return parts[0], secs

def bundles(sha, bench, cmms, cls, truth):
    rec = bench[sha]; t = truth[sha]
    m2f = {m["name"]: m["file"] for m in t["methods"]}
    c2f = {c["name"]: c["file"] for c in t["classes"]}
    files = F._split_files(rec["diff"])
    order = []                                   # original file order
    fdiff, fw = {}, {}
    for f in files:
        fl = dfile(f["header"][0]); order.append(fl)
        fdiff[fl] = "\n".join(f["header"]) + "\n" + "\n".join(h["hdr"] + "\n" + "\n".join(h["body"]) for h in f["hunks"])
        fw[fl] = sum(nt(b) for h in f["hunks"] for b in h["body"] if b[:1] in "+-" and not b.startswith(("+++", "---")))
    mhdr, secs = split_methods(cmms.get(sha, ""))
    fmeth = {}
    for nm, txt in secs:
        fmeth.setdefault(m2f.get(nm, "?"), ""); fmeth[m2f.get(nm, "?")] += txt
    fcls = {}
    for line in cls.get(sha, "").splitlines():
        mm = re.match(r"(.+?): ", line)
        if mm and mm.group(1) in c2f:
            fcls.setdefault(c2f[mm.group(1)], []).append(line)
    items = {}
    for fl in set(order) | set(fmeth) | set(fcls):
        d = fdiff.get(fl, ""); ms = fmeth.get(fl, ""); cs = "\n".join(fcls.get(fl, []))
        items[fl] = dict(file=fl, d=d, ms=ms, cs=cs, dtok=nt(d), cost=nt(d) + nt(ms) + nt(cs), w=fw.get(fl, 0))
    return mhdr, order, items

def assemble(sha, bench, cmms, cls, truth, fidex_reserve, explain_cap):
    rec = bench[sha]
    pr = F.build_pr_text_gated(rec); iss = F.build_issue_text(rec)  # STRICT: drop PR if commit predates it
    fixed = SYS + SCAFF + GEN + fidex_reserve + 80 + nt(pr) + nt(iss) + nt(F.FALLBACK_IMPORTANCE_MULTI)  # +80 = omission marker
    total_budget = W - fixed
    mhdr, order, items = bundles(sha, bench, cmms, cls, truth)
    # greedy by change weight, two constraints (total + kept-diff <= explain_cap; explain_cap huge for OMG)
    keep = set(); used_total = nt(mhdr); used_diff = 0
    for fl in sorted(items, key=lambda x: -items[x]["w"]):
        it = items[fl]
        if used_total + it["cost"] <= total_budget and used_diff + it["dtok"] <= explain_cap:
            keep.add(fl); used_total += it["cost"]; used_diff += it["dtok"]
    truncated = len(keep) < len(items)
    # reconstruct in original order
    kept_diff = "\n".join(items[fl]["d"] for fl in order if fl in keep and items[fl]["d"])
    n_drop = len(items) - len(keep)
    if truncated:
        kept_diff += f"\n... [{n_drop} of {len(items)} changed files omitted to fit the context window] ..."
    msum = mhdr + "".join(items[fl]["ms"] for fl in order if fl in keep and items[fl]["ms"]) or F.FALLBACK_METHOD_SUMMARIES
    csum = "\n".join(items[fl]["cs"] for fl in order if fl in keep and items[fl]["cs"]) or F.FALLBACK_CLASS_SUMMARY
    return dict(sha=sha, kept_diff=kept_diff, msum=msum, csum=csum, pr=pr, iss=iss,
                truncated=truncated, n_files=len(items), n_kept=len(keep), kept_diff_tok=nt(kept_diff))

def final_tokens(a, fidex_expl):
    git_diff = "\n" + a["kept_diff"] + "\n\n" + fidex_expl
    user = F.USER_PROMPT_TMPL.format(git_diff=git_diff, changed_files_importance=F.FALLBACK_IMPORTANCE_MULTI,
        changed_method_summaries=a["msum"], changed_class_functionality_summary=a["csum"],
        associated_issues=a["iss"], associated_pull_requests=a["pr"])
    return SYS + nt(user)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=["omega", "omg"], default="omega")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--base-url", default="http://0.0.0.0:8001/v1")
    ap.add_argument("--api-key", default="lm-studio")
    ap.add_argument("--model", default="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
    ap.add_argument("--no-fidex-gen", action="store_true", help="skip FIDEX generation; reserve its tokens only")
    args = ap.parse_args()

    is_omega = args.pipeline == "omega"
    msum_file = "summaries_cmms.jsonl" if is_omega else "summaries_mms.jsonl"
    cls_file = "summaries_class_omega.jsonl" if is_omega else "summaries_class_omg.jsonl"
    fidex_reserve = FIDEX_RESERVE if is_omega else 0
    explain_cap = EXPLAIN_CAP if is_omega else 10**9
    print(f"pipeline={args.pipeline}  methods={msum_file}  classes={cls_file}  fidex={'yes' if is_omega else 'no (raw diff)'}")

    bench = _load(BENCH)
    cmms = {s: r["changed_method_summaries"] for s, r in _load(str(ROOT/f"analysis/context/out/{msum_file}")).items()}
    cls = {s: r["changed_class_functionality_summary"] for s, r in _load(str(ROOT/f"analysis/context/out/{cls_file}")).items()}
    truth = {r["sha"]: r for r in (json.loads(l) for l in open(ROOT/"analysis/context/out/code_context_366_truth.jsonl"))}
    shas = [s for s in bench if s in cmms and s in cls and s in truth]
    if args.limit: shas = shas[:args.limit]

    asm = {s: assemble(s, bench, cmms, cls, truth, fidex_reserve, explain_cap) for s in shas}

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    fidex = {}
    if args.no_fidex_gen or not is_omega:
        for s in shas: fidex[s] = ""  # OMG: raw diff, no FIDEX explanation
    else:
        def gen(s):
            return s, fidex_runner_explain(client, args.model, asm[s]["kept_diff"])
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(gen, s) for s in shas]
            for f in as_completed(futs):
                s, txt = f.result(); fidex[s] = txt; done += 1
                if done % 50 == 0 or done == len(shas): print(f"  FIDEX explanations: {done}/{len(shas)}", file=sys.stderr)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in shas:
        ft = final_tokens(asm[s], fidex.get(s, "")) + (fidex_reserve if args.no_fidex_gen else 0)
        a = asm[s]
        rows.append(dict(sha=s, tier=bench[s]["tier"], n_files=a["n_files"], n_kept=a["n_kept"],
                         truncated=a["truncated"], kept_diff_tok=a["kept_diff_tok"],
                         fidex_tok=nt(fidex.get(s, "")), final_input_tok=ft, fits=ft + GEN <= W))
    outf = OUTDIR / f"prompts_{args.pipeline}.jsonl"
    with open(outf, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")

    import statistics as st
    fin = [r["final_input_tok"] for r in rows]
    tr = [r for r in rows if r["truncated"]]
    nofit = [r for r in rows if not r["fits"]]
    def q(v, p): v = sorted(v); return v[min(len(v)-1, int(p*len(v)))]
    print(f"\n=== {args.pipeline.upper()} prompts, N={len(rows)} ===")
    print(f"  final input tokens: median {int(st.median(fin)):,}  p90 {q(fin,.9):,}  p95 {q(fin,.95):,}  max {max(fin):,}")
    print(f"  TRUNCATED: {len(tr)}/{len(rows)} ({100*len(tr)/len(rows):.1f}%)")
    from collections import Counter
    print(f"    by tier: {dict(sorted(Counter(r['tier'][:2] for r in tr).items()))}")
    print(f"  still over 16K after truncation: {len(nofit)} {[r['sha'][:8] for r in nofit][:10]}")
    print(f"  -> {outf}")

def fidex_runner_explain(client, model, diff):
    return F.explain_diff(client, model, diff)

if __name__ == "__main__":
    main()
