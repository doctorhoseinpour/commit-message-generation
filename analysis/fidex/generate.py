#!/usr/bin/env python3
"""
Unified candidate generator for the B-vs-C study (RQ1), on the LOCKED bundled-truncation design.

Both pipelines share the SAME assembly (build_prompts.assemble -> bundled per-file truncation),
the SAME final prompt template (fidex_runner.USER_PROMPT_TMPL + SYSTEM_MSG), and the SAME
format_output parser. They differ ONLY in the two things that are supposed to differ:

  B (OMEGA): CMMS method summaries + class-omega summaries (doc-stripped) + FIDEX explanation
             appended to the kept diff.  Backend: a local SLM (vLLM @ :8001).
  C (OMG)  : MMS method summaries + class-omg summaries (docs kept) + RAW kept diff, NO FIDEX.
             Backend: gpt-4o (OpenAI), substituting OMG's retired gpt-4-0613.

This supersedes fidex_runner.run_bench's interim diff-only truncation so B and C are a controlled
comparison (identical context budgeting; only model + pipeline-specific context differ).

Coverage: all 366 (commits with no changed-class summary fall back to OMEGA's no-op class string,
matching the earlier B pilot). Summaries are generated locally by Llama for BOTH pipelines.

USAGE
  # OMG (candidate C) -- needs OPENAI_API_KEY
  OPENAI_API_KEY=sk-... .venv/bin/python analysis/fidex/generate.py --pipeline omg \
      --model gpt-4o --out candidate_C.jsonl
  # OMEGA (candidate B) -- needs the SLM server up on :8001
  .venv/bin/python analysis/fidex/generate.py --pipeline omega \
      --model hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --out candidate_B.jsonl
  # Dry run (no model call): assemble + build prompt + count tokens, persist prompt text.
  #   OMG dry-run is fully offline; OMEGA dry-run still needs the SLM for the FIDEX call
  #   unless you also pass --skip-fidex (reserves FIDEX tokens, leaves the explanation blank).
  .venv/bin/python analysis/fidex/generate.py --pipeline omg --dry-run --out dryrun_C.jsonl

  # subset: --per-tier N (stratified) or --shas a,b,c ; default = all 366
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_prompts as BP
import fidex_runner as F
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = HERE / "out"
CTX_WINDOW = BP.W           # 16384
GEN_MAX_TOKENS = BP.GEN     # 500

# ---- COST GUARDRAILS -------------------------------------------------------------------------
# USD per 1M tokens (input, output). Update from the provider pricing page if it changes.
# Unknown models fall back to a deliberately HIGH price so the estimate over-, never under-counts.
PRICING = {
    "gpt-4o":          (2.50, 10.00),
    "gpt-4o-mini":     (0.15,  0.60),
    "gpt-4-turbo":     (10.00, 30.00),
    "gpt-4-0613":      (30.00, 60.00),
}
PRICE_UNKNOWN = (30.00, 60.00)        # conservative fallback for unrecognized paid models
EST_OUTPUT_TOKENS = 220               # typical commit-msg output; cap is GEN_MAX_TOKENS=500
EST_SAFETY = 1.20                     # inflate the estimate 20% so the quote is never under the bill
FULL_RUN_LIMIT = 50                   # >this many commits needs --yes-full (pilot=24 passes freely)
# NOTE: --max-budget defaults to None (NO local cap) — provider-side limits are the hard backstop.
# The pre-flight estimate and live mid-run spend are always shown regardless (dashboard, not gate).


def is_local_backend(base_url):
    """A vLLM/localhost backend is free; anything else is a paid API we must guard."""
    return bool(base_url) and ("0.0.0.0" in base_url or "localhost" in base_url or "127.0.0.1" in base_url)


def price_for(model):
    return PRICING.get(model, PRICE_UNKNOWN), (model not in PRICING)


def load_done_shas(out_path):
    """Shas already generated successfully (non-empty candidate, no error) in an existing output."""
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("error"):
                continue
            cand = r.get("candidate_B") or r.get("candidate_C") or ""
            if str(cand).strip():
                done.add(r["sha"])
    return done


def load_inputs(pipeline):
    """Return (bench, cmms, cls, truth) dicts keyed by sha for the chosen pipeline."""
    is_omega = pipeline == "omega"
    msum_file = "summaries_cmms.jsonl" if is_omega else "summaries_mms.jsonl"
    cls_file = "summaries_class_omega.jsonl" if is_omega else "summaries_class_omg.jsonl"
    bench = BP._load(str(BP.BENCH))
    cmms = {s: r["changed_method_summaries"]
            for s, r in BP._load(str(ROOT / f"analysis/context/out/{msum_file}")).items()}
    cls = {s: r["changed_class_functionality_summary"]
           for s, r in BP._load(str(ROOT / f"analysis/context/out/{cls_file}")).items()}
    truth = {r["sha"]: r for r in
             (json.loads(l) for l in open(ROOT / "analysis/context/out/code_context_366_truth.jsonl"))}
    return bench, cmms, cls, truth


def select_shas(bench, cmms, truth, args):
    """All commits with a method-summary + truth entry (=366). class summary is optional (falls back).
    Optional subset via --shas / --per-tier."""
    base = [s for s in bench if s in cmms and s in truth]
    if args.shas:
        want = set(args.shas.split(","))
        return [s for s in base if s in want or s[:8] in want]
    if args.per_tier:
        recs = [bench[s] for s in base]
        picked = F.stratified_sample(recs, args.per_tier)
        return [r["sha"] for r in picked]
    return base


def build_final_prompt(a, fidex_expl):
    """Assemble the (system, user) final-generation prompt from a bundled-context dict `a`."""
    git_diff = "\n" + a["kept_diff"] + "\n\n" + fidex_expl
    user = F.USER_PROMPT_TMPL.format(
        git_diff=git_diff,
        changed_files_importance=F.FALLBACK_IMPORTANCE_MULTI,
        changed_method_summaries=a["msum"],
        changed_class_functionality_summary=a["csum"],
        associated_issues=a["iss"],
        associated_pull_requests=a["pr"],
    )
    return F.SYSTEM_MSG, user


def generate_one(client, model, system, user):
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0,
        max_tokens=GEN_MAX_TOKENS,
    )
    raw = resp.choices[0].message.content
    u = getattr(resp, "usage", None)
    usage = (getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0) if u else (0, 0)
    return raw, F.format_output(raw), usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=["omega", "omg"], required=True)
    ap.add_argument("--model", default=None, help="omega: SLM id; omg: gpt-4o")
    ap.add_argument("--base-url", default=None, help="default: SLM :8001 for omega, OpenAI for omg")
    ap.add_argument("--api-key", default=None, help="default: lm-studio for omega, $OPENAI_API_KEY for omg")
    ap.add_argument("--per-tier", type=int, default=0, help="stratified subset: N per difficulty tier")
    ap.add_argument("--shas", default="", help="comma-separated shas (or 8-char prefixes) subset")
    ap.add_argument("--workers", type=int, default=0,
                    help="concurrent model calls (0=auto: 24 SLM / 2 OpenAI). Keep OpenAI low: a "
                         "new-tier gpt-4o org is ~30K TPM and big prompts blow that with high concurrency.")
    ap.add_argument("--max-retries", type=int, default=8,
                    help="SDK retries per call (auto-honors 429 Retry-After); high = ride out TPM limits")
    ap.add_argument("--req-timeout", type=float, default=120.0, help="per-request timeout (s)")
    ap.add_argument("--dry-run", action="store_true", help="assemble + build prompt, NO final model call")
    ap.add_argument("--skip-fidex", action="store_true",
                    help="omega only: don't generate the FIDEX explanation (reserve its tokens, leave blank)")
    ap.add_argument("--out", default=None)
    # ---- cost guardrails ----
    ap.add_argument("--yes", action="store_true",
                    help="skip the interactive cost-confirmation prompt (for scripted runs)")
    ap.add_argument("--yes-full", action="store_true",
                    help=f"allow processing more than {FULL_RUN_LIMIT} commits (the full-run lock)")
    ap.add_argument("--resume", action="store_true",
                    help="skip shas already generated in --out and APPEND (no re-billing on restart)")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow overwriting a non-empty existing --out file")
    ap.add_argument("--max-budget", type=float, default=None,
                    help="optional local USD cap; if omitted, NO local cap — rely on provider-side "
                         "limits. The pre-flight estimate and live mid-run spend are ALWAYS shown.")
    args = ap.parse_args()

    is_omega = args.pipeline == "omega"
    cand_key = "candidate_B" if is_omega else "candidate_C"

    # pipeline-aware backend defaults
    model = args.model or ("hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4" if is_omega else "gpt-4o")
    base_url = args.base_url or ("http://0.0.0.0:8001/v1" if is_omega else None)  # None = OpenAI default
    api_key = args.api_key or ("lm-studio" if is_omega else os.getenv("OPENAI_API_KEY", ""))
    workers = args.workers or (24 if is_omega else 2)
    out_name = args.out or (f"{cand_key}.jsonl")

    # FIDEX is OMEGA-only; OMG always raw diff. --skip-fidex blanks it for OMEGA dry-runs.
    do_fidex = is_omega and not args.skip_fidex
    fidex_reserve = BP.FIDEX_RESERVE if is_omega else 0
    explain_cap = BP.EXPLAIN_CAP if is_omega else 10 ** 9

    need_client = (do_fidex) or (not args.dry_run)
    if need_client and not args.dry_run and not is_omega and not api_key:
        sys.exit("ERROR: OMG generation needs OPENAI_API_KEY (or --api-key). Set it, or use --dry-run.")
    # max_retries: the SDK auto-honors the 429 Retry-After header with backoff, so a generous
    # count lets a TPM-limited org (e.g. gpt-4o new-tier 30K TPM) drain bursts instead of crashing.
    client = (OpenAI(base_url=base_url, api_key=api_key or "none",
                     max_retries=args.max_retries, timeout=args.req_timeout)
              if need_client else None)

    paid = need_client and not args.dry_run and not is_local_backend(base_url)

    bench, cmms, cls, truth = load_inputs(args.pipeline)
    shas = select_shas(bench, cmms, truth, args)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / out_name

    # ---- GUARDRAIL: resume / overwrite protection (don't clobber or re-bill a finished run) ----
    write_mode = "w"
    if not args.dry_run and out_path.exists() and out_path.stat().st_size > 0:
        if args.resume:
            done = load_done_shas(out_path)
            before = len(shas)
            shas = [s for s in shas if s not in done]
            write_mode = "a"
            print(f"[resume] {len(done)} already done in {out_path.name}; "
                  f"{len(shas)} of {before} remaining", file=sys.stderr)
            if not shas:
                print("[resume] nothing left to do — exiting without any API call.", file=sys.stderr)
                return
        elif args.overwrite:
            print(f"[overwrite] replacing existing {out_path.name}", file=sys.stderr)
        else:
            sys.exit(f"REFUSING to overwrite non-empty {out_path} — pass --resume (skip done, append) "
                     f"or --overwrite (replace). This protects a finished run from being re-billed.")

    # ---- GUARDRAIL: full-run lock (stops an accidental all-366 when you meant a pilot) ----
    if not args.dry_run and len(shas) > FULL_RUN_LIMIT and not args.yes_full:
        sys.exit(f"FULL-RUN LOCK: {len(shas)} commits > limit {FULL_RUN_LIMIT}. "
                 f"Re-run with --yes-full to confirm a large run (pilots <= {FULL_RUN_LIMIT} run freely).")

    print(f"pipeline={args.pipeline}  model={model if not args.dry_run else '(dry-run, no model)'}  "
          f"backend={base_url or 'OpenAI'}  commits={len(shas)}  fidex={'yes' if do_fidex else 'no'}  "
          f"workers={workers}", file=sys.stderr)

    # 1) assemble bundled context for every commit (CPU only)
    asm = {s: BP.assemble(s, bench, cmms, cls, truth, fidex_reserve, explain_cap) for s in shas}

    # 2) FIDEX explanations (OMEGA only), batched against the SLM server
    fidex = {s: "" for s in shas}
    if do_fidex:
        def _explain(s):
            return s, F.explain_diff(client, model, asm[s]["kept_diff"])
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_explain, s) for s in shas]):
                s, txt = fut.result(); fidex[s] = txt; done += 1
                if done % 25 == 0 or done == len(shas):
                    print(f"  FIDEX: {done}/{len(shas)}", file=sys.stderr)

    # 3) final generation (batched), or dry-run prompt-only
    def _row(s, raw, msg, n_tok):
        a = asm[s]; rec = bench[s]
        return {
            "sha": s, "repo_full_name": rec.get("repo_full_name"), "tier": rec.get("tier"),
            "churn": rec.get("churn"), "n_files": a["n_files"], "n_kept": a["n_kept"],
            "truncated": a["truncated"], "kept_diff_tok": a["kept_diff_tok"],
            "prompt_tokens": n_tok, "fits": n_tok + GEN_MAX_TOKENS <= CTX_WINDOW,
            "candidate_A": rec.get("commit_message"),
            cand_key + "_raw": raw, cand_key: msg,
            "fidex_diff_summary": fidex[s] if is_omega else None,
            "context": {"kept_diff": a["kept_diff"], "changed_method_summaries": a["msum"],
                        "changed_class_functionality_summary": a["csum"],
                        "associated_issues": a["iss"], "associated_pull_requests": a["pr"]},
        }

    prompts = {}
    for s in shas:
        system, user = build_final_prompt(asm[s], fidex[s])
        prompts[s] = (system, user, F._nt(F.SYSTEM_MSG) + F._nt(user))

    # ---- GUARDRAIL: pre-flight cost estimate + confirmation (paid backends only) ----
    if paid:
        (p_in, p_out), unknown = price_for(model)
        in_tok = sum(prompts[s][2] for s in shas)
        out_tok = len(shas) * EST_OUTPUT_TOKENS
        est = (in_tok / 1e6 * p_in + out_tok / 1e6 * p_out) * EST_SAFETY
        print("\n" + "-" * 64, file=sys.stderr)
        print(f"COST ESTIMATE — {args.pipeline.upper()} via {model}", file=sys.stderr)
        print(f"  commits         : {len(shas)}", file=sys.stderr)
        print(f"  input tokens    : ~{in_tok:,}", file=sys.stderr)
        print(f"  output tokens   : ~{out_tok:,} (assumed {EST_OUTPUT_TOKENS}/commit, cap {GEN_MAX_TOKENS})", file=sys.stderr)
        print(f"  price/1M (in/out): ${p_in}/${p_out}" + ("  [UNKNOWN MODEL — conservative price]" if unknown else ""), file=sys.stderr)
        cap_str = f"${args.max_budget:.2f}" if args.max_budget is not None else "none (provider-enforced)"
        print(f"  ESTIMATE (x{EST_SAFETY} safety): ${est:.2f}   budget cap: {cap_str}", file=sys.stderr)
        print("-" * 64, file=sys.stderr)
        if args.max_budget is not None and est > args.max_budget:
            sys.exit(f"ABORT: estimate ${est:.2f} exceeds --max-budget ${args.max_budget:.2f}. "
                     f"Lower the scope (--per-tier/--shas) or raise --max-budget if you're sure.")
        if not args.yes:
            try:
                ans = input(f"Proceed and spend ~${est:.2f}? [y/N] ").strip().lower()
            except EOFError:
                ans = ""
            if ans not in ("y", "yes"):
                sys.exit("aborted by user (no API calls made).")

    t0 = time.time()
    n = 0
    results = {}   # sha -> (raw, msg, error)
    errors = []
    write_lock = threading.Lock()
    budget = {"cost": 0.0, "stop": False}    # ---- GUARDRAIL: in-run budget kill-switch state
    (p_in, p_out), _ = price_for(model)
    fout = open(out_path, write_mode)
    try:
        if args.dry_run:
            for s in shas:
                system, user, n_tok = prompts[s]
                row = _row(s, "", "", n_tok)
                row["dry_run_prompt"] = {"system": system, "user": user}
                fout.write(json.dumps(row) + "\n"); n += 1
        else:
            def _gen(s):
                if budget["stop"]:                            # already over budget -> don't call the API
                    return s, "", "", "SKIPPED: budget cap reached", (0, 0)
                system, user, _ = prompts[s]
                try:
                    raw, msg, usage = generate_one(client, model, system, user)
                    return s, raw, msg, None, usage
                except Exception as e:                        # isolate: one failure != batch death
                    return s, "", "", repr(e), (0, 0)
            done = 0
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for fut in as_completed([ex.submit(_gen, s) for s in shas]):
                    s, raw, msg, err, usage = fut.result()
                    results[s] = (raw, msg, err)
                    # accumulate real spend from API usage and trip the kill-switch if over cap
                    if paid and usage != (0, 0):
                        with write_lock:
                            budget["cost"] += usage[0] / 1e6 * p_in + usage[1] / 1e6 * p_out
                            if (args.max_budget is not None and budget["cost"] >= args.max_budget
                                    and not budget["stop"]):
                                budget["stop"] = True
                                print(f"  !! BUDGET KILL-SWITCH: spent ~${budget['cost']:.2f} >= cap "
                                      f"${args.max_budget:.2f}; stopping further calls.", file=sys.stderr)
                    row = _row(s, raw, msg, prompts[s][2])
                    if err:
                        row["error"] = err; errors.append((s, err))
                    with write_lock:                          # incremental write: crash keeps progress
                        fout.write(json.dumps(row) + "\n"); fout.flush()
                    n += 1; done += 1
                    step = 5 if len(shas) <= 50 else 25
                    if done % step == 0 or done == len(shas) or err:
                        tag = f" ERROR {err[:60]}" if err else ""
                        sp = f" ~${budget['cost']:.2f}" if paid else ""
                        print(f"  GEN: {done}/{len(shas)} {s[:8]}{sp}{tag}", file=sys.stderr)
    finally:
        fout.close()
    if paid:
        print(f"  actual spend (from API usage): ~${budget['cost']:.4f}", file=sys.stderr)

    # report
    toks = [prompts[s][2] for s in shas]
    nofit = [s for s in shas if prompts[s][2] + GEN_MAX_TOKENS > CTX_WINDOW]
    trunc = [s for s in shas if asm[s]["truncated"]]
    import statistics as st
    print(f"\n=== {args.pipeline.upper()} {'DRY-RUN' if args.dry_run else 'GENERATION'}  N={n} ===")
    print(f"  prompt tokens: median {int(st.median(toks)):,}  max {max(toks):,}")
    print(f"  truncated (bundled): {len(trunc)}/{n}")
    print(f"  over window after truncation: {len(nofit)} {[x[:8] for x in nofit][:8]}")
    if not args.dry_run:
        leaks = sum(1 for s in shas if results[s][1].lstrip().startswith("{"))
        empties = sum(1 for s in shas if not results[s][1].strip())
        print(f"  raw-JSON leaks: {leaks}   empty messages: {empties}")
        print(f"  errors: {len(errors)}" + (f"  e.g. {errors[0][1][:80]}" if errors else ""))
        print(f"  elapsed: {time.time()-t0:.0f}s")
        if errors:
            print(f"  !! {len(errors)} commit(s) failed (rows carry an 'error' field) — re-run with "
                  f"--shas {','.join(s[:8] for s, _ in errors[:20])} after the limit resets")
    print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
