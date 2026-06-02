#!/usr/bin/env python3
"""
TEST-ONLY: precompute the OMEGA / candidate-B final-generation prompt for all 366 commits
and report whether everything checks out BEFORE the real generation run.

These prompts are NOT consumed by the pipeline. fidex_runner.py assembles its own prompts at
run time; this script just exercises the SAME code paths (assemble_context_from_record's logic,
the summary wiring we just added, the prompt template, the tokenizer) over the whole benchmark
so we catch data/wiring/fit problems up front.

What it validates per commit:
  - record loads and has the required fields (sha, diff, ...)
  - the precomputed CMMS + class summaries actually resolve by sha (real vs no-op fallback)
  - PR temporal gate (kept vs dropped) and issue presence
  - the final-gen prompt assembles without error
  - prompt token length vs the 16K window (does it fit with room for the 500-token answer?)

FIDEX explanation (part of git_diff):
  - default (offline): the deterministic Diff-Narrator narrative is used as a PROXY for the
    FIDEX text -> no GPU, fast, token counts are APPROXIMATE.
  - --with-fidex: make the real FIDEX call per commit against the running SLM server -> EXACT
    token counts, ~minutes of GPU.

Outputs:
  analysis/fidex/out/precompute_prompts_TEST.jsonl   (per-commit: flags, token counts, full prompt)
  analysis/fidex/out/precompute_prompts_summary.json (aggregate report)
"""
import argparse
import json
import os
import statistics
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fidex_runner as F  # reuse the exact pipeline code

CTX_WINDOW = 16384
GEN_MAX_TOKENS = 500           # generate_message uses max_tokens=500
FIT_LIMIT = CTX_WINDOW - GEN_MAX_TOKENS  # prompt must leave room for the answer


def chat_tokens(system_msg, user_prompt):
    """Token count of the actual chat the server receives (chat template applied)."""
    tok = F._tok()
    msgs = [{"role": "system", "content": system_msg},
            {"role": "user", "content": user_prompt}]
    try:
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        return len(ids)
    except Exception:
        # fallback: raw token count of concatenation (slightly under-counts template tokens)
        return F._nt(system_msg + "\n" + user_prompt)


def fidex_text(client, model, raw_diff, with_fidex):
    """Return (diff_summary, mode). Live FIDEX call, or the deterministic narrator proxy."""
    if with_fidex:
        return F.explain_diff(client, model, raw_diff), "live"
    return F.narrator.get_narrative(raw_diff), "narrator-proxy"


def build_prompt_for(rec, client, model, with_fidex):
    sha = rec.get("sha", "")
    raw_diff = rec["diff"]
    diff_summary, fidex_mode = fidex_text(client, model, raw_diff, with_fidex)
    git_diff = "\n" + raw_diff + "\n\n" + diff_summary  # == Agent_tools use_fidex branch

    cmms = F.cmms_for(sha)
    cls = F.class_summary_for(sha)
    issues = F.build_issue_text(rec)
    prs = F.build_pr_text_gated(rec)
    importance = F.build_importance(rec)

    user_prompt = F.USER_PROMPT_TMPL.format(
        git_diff=git_diff,
        changed_files_importance=importance,
        changed_method_summaries=cmms,
        changed_class_functionality_summary=cls,
        associated_issues=issues,
        associated_pull_requests=prs,
    )
    n_tok = chat_tokens(F.SYSTEM_MSG, user_prompt)

    flags = {
        "cmms_real": cmms != F.FALLBACK_METHOD_SUMMARIES,
        "class_real": cls != F.FALLBACK_CLASS_SUMMARY,
        "pr_kept": prs != F.NO_PR,
        "pr_gated": F.pr_predates(sha),
        "issue_present": issues != F.NO_ISSUE,
        "fidex_mode": fidex_mode,
    }
    return user_prompt, n_tok, flags, diff_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-fidex", action="store_true",
                    help="make the real FIDEX LLM call per commit (exact tokens, needs server)")
    ap.add_argument("--base-url", default=os.getenv("SLM_BASE_URL", "http://0.0.0.0:8001/v1"))
    ap.add_argument("--api-key", default=os.getenv("SLM_API_KEY", "lm-studio"))
    ap.add_argument("--model", default=os.getenv("SLM_MODEL",
                    "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N commits (debug)")
    ap.add_argument("--out", default="precompute_prompts_TEST.jsonl")
    args = ap.parse_args()

    client = None
    if args.with_fidex:
        from openai import OpenAI
        client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    records = F.load_bench()
    if args.limit:
        records = records[:args.limit]
    F.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = F.OUT_DIR / args.out

    rows, errors = [], []
    tok_by_tier = {}
    with open(out_path, "w") as fout:
        for i, rec in enumerate(records, 1):
            sha = rec.get("sha", f"<row{i}>")
            tier = rec.get("tier", "?")
            try:
                prompt, n_tok, flags, diff_summary = build_prompt_for(rec, client, args.model, args.with_fidex)
                rec_out = {
                    "sha": sha,
                    "repo_full_name": rec.get("repo_full_name"),
                    "tier": tier,
                    "n_files": rec.get("n_files"),
                    "churn": rec.get("churn"),
                    "prompt_tokens": n_tok,
                    "fits_window": n_tok <= CTX_WINDOW,
                    "fits_with_answer": n_tok <= FIT_LIMIT,
                    **flags,
                    "user_prompt": prompt,
                    "fidex_diff_summary": diff_summary,
                }
                fout.write(json.dumps(rec_out) + "\n")
                rows.append(rec_out)
                tok_by_tier.setdefault(tier, []).append(n_tok)
                mark = "OK " if rec_out["fits_with_answer"] else ("FIT?" if rec_out["fits_window"] else "OVER")
                print(f"[{i}/{len(records)}] {mark} {tier:>14} {sha[:8]} "
                      f"{n_tok:>6} tok  cmms={'R' if flags['cmms_real'] else '-'} "
                      f"cls={'R' if flags['class_real'] else '-'} "
                      f"pr={'kept' if flags['pr_kept'] else 'drop'} "
                      f"iss={'Y' if flags['issue_present'] else '-'}")
            except Exception as e:
                errors.append({"sha": sha, "tier": tier, "error": repr(e),
                               "trace": traceback.format_exc()})
                print(f"[{i}/{len(records)}] ERROR {sha[:8]}: {e}", file=sys.stderr)

    # ---- aggregate report ----
    toks = [r["prompt_tokens"] for r in rows]
    def pct(p, xs):
        xs = sorted(xs); k = max(0, min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1)))))
        return xs[k] if xs else 0
    summary = {
        "n_records": len(records),
        "n_ok": len(rows),
        "n_errors": len(errors),
        "fidex_mode": "live" if args.with_fidex else "narrator-proxy (APPROX tokens)",
        "model": args.model,
        "ctx_window": CTX_WINDOW,
        "fit_limit_with_answer": FIT_LIMIT,
        "tokens": {
            "median": int(statistics.median(toks)) if toks else 0,
            "p95": pct(95, toks),
            "max": max(toks) if toks else 0,
            "min": min(toks) if toks else 0,
        },
        "overflow_window": sum(1 for r in rows if not r["fits_window"]),
        "overflow_with_answer": sum(1 for r in rows if not r["fits_with_answer"]),
        "cmms_real": sum(1 for r in rows if r["cmms_real"]),
        "class_real": sum(1 for r in rows if r["class_real"]),
        "pr_kept": sum(1 for r in rows if r["pr_kept"]),
        "pr_gated": sum(1 for r in rows if r["pr_gated"]),
        "issue_present": sum(1 for r in rows if r["issue_present"]),
        "by_tier": {t: {"n": len(v), "median": int(statistics.median(v)),
                        "max": max(v), "overflow_with_answer":
                        sum(1 for r in rows if r["tier"] == t and not r["fits_with_answer"])}
                    for t, v in sorted(tok_by_tier.items())},
        "errors": errors,
        "largest_prompts": sorted(
            [{"sha": r["sha"], "tier": r["tier"], "tokens": r["prompt_tokens"],
              "n_files": r["n_files"]} for r in rows],
            key=lambda x: -x["tokens"])[:10],
    }
    summ_path = F.OUT_DIR / "precompute_prompts_summary.json"
    summ_path.write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 70)
    print(f"PRECOMPUTE REPORT  ({summary['fidex_mode']})")
    print("=" * 70)
    print(f"  records           : {summary['n_records']}")
    print(f"  assembled OK      : {summary['n_ok']}")
    print(f"  errors            : {summary['n_errors']}")
    print(f"  prompt tokens     : median {summary['tokens']['median']}  "
          f"p95 {summary['tokens']['p95']}  max {summary['tokens']['max']}")
    print(f"  > {CTX_WINDOW} (hard overflow)   : {summary['overflow_window']}")
    print(f"  > {FIT_LIMIT} (no room for 500 ans): {summary['overflow_with_answer']}")
    print(f"  CMMS real / fallback : {summary['cmms_real']} / {summary['n_ok'] - summary['cmms_real']}")
    print(f"  class real / fallback: {summary['class_real']} / {summary['n_ok'] - summary['class_real']}")
    print(f"  PR kept / gated      : {summary['pr_kept']} / {summary['pr_gated']}")
    print(f"  issue present        : {summary['issue_present']}")
    print("  by tier:")
    for t, s in summary["by_tier"].items():
        print(f"    {t:>14}: n={s['n']:>3}  median={s['median']:>6}  max={s['max']:>6}  "
              f"no-room={s['overflow_with_answer']}")
    if errors:
        print(f"\n  !! {len(errors)} ERROR(S) — see precompute_prompts_summary.json")
    print(f"\n  per-commit -> {out_path}")
    print(f"  summary    -> {summ_path}")


if __name__ == "__main__":
    main()
