#!/usr/bin/env python3
"""
Faithful LLM-judge runner built on the official `cmeval` package (judge/), Zeng et al. ICSE'26.

Config is the paper's validated optimum and is NOT re-implemented here -- we call cmeval directly:
  dimension = "unified", prompt_strategy = "few-shot-cot"
  (-> UNIFIED_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_COT, verbatim, with the 4 few-shot exemplars + CoT)
  top_p = 0.5, max_tokens = 8192, 3 runs averaged.
  temperature = 0.25 for GPT-4 (proprietary) ; 0.0 for open models (QwQ)  [paper section 3.3].

Two modes:
  gate  : reproduce the paper's RQ1 human-correlation on judge/datasets/commits.csv (400 human-rated
          commits) -> Spearman vs the human What/Why columns. Proves our judge setup is faithful on
          data with KNOWN ground truth before we score our own benchmark.
  pilot : score candidate A (shipped message) and candidate B (FIDEX) from analysis/fidex/out against
          each commit's raw diff. Blinded by construction (judge sees only diff+message).
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from cmeval import evaluate_commits

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/aidev/build/curated_benchmark.jsonl"
COMMITS = ROOT / "judge/datasets/commits.csv"
FIDEX_OUT = ROOT / "analysis/fidex/out/candidate_B.jsonl"
OUT_DIR = Path(__file__).resolve().parent / "out"


def temp_for_model(model):
    # paper 3.3: 0.25 for proprietary GPT-4, 0 for open models
    return 0.25 if model.lower().startswith(("gpt-", "o1", "o3")) else 0.0


# ---- COST GUARDRAILS (ported from analysis/fidex/generate.py) --------------------------------
# USD per 1M tokens (input, output). Update from the provider pricing page if it changes.
PRICING = {
    "gpt-4o":      (2.50, 10.00),
    "gpt-4o-mini": (0.15,  0.60),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-4-0613":  (30.00, 60.00),
}
PRICE_UNKNOWN = (30.00, 60.00)   # conservative fallback so the estimate over-, never under-counts
EST_OUTPUT_TOKENS = 700          # judge CoT "Reason" + the small JSON; cap is openai_max_tokens=8192
EST_SAFETY = 1.30                # inflate estimate so the quote isn't under the bill
FULL_RUN_LIMIT = 60              # >this many commits needs --yes-full (pilot 24 / gate 50 run free)
# NOTE: --max-budget defaults to None (NO local cap) — provider-side limits are the hard backstop.
# Estimate + confirm are always shown. NB: no in-run kill-switch — cmeval owns the scoring loop and
# doesn't expose per-call usage, so spend can't be tripped mid-run; rely on the pre-flight estimate
# + the provider cap. (This is the one guardrail generate.py has that the judge structurally cannot.)


def is_local_backend(base_url):
    return bool(base_url) and any(h in base_url for h in ("0.0.0.0", "localhost", "127.0.0.1"))


def price_for(model):
    return PRICING.get(model, PRICE_UNKNOWN), (model not in PRICING)


def _enc_for(model):
    try:
        import tiktoken
        try:
            return tiktoken.encoding_for_model(model)
        except Exception:
            return tiktoken.get_encoding("o200k_base")
    except Exception:
        return None


def preflight_cost(args, items, n_commits):
    """items: flat list of {diff,message} dicts that WILL be sent (one per side per commit, pre-reps).
    Prints a cost estimate, enforces the full-run lock + optional --max-budget, asks to confirm.
    Local backends are free -> skipped. May sys.exit on abort/decline."""
    # full-run lock applies regardless of backend (protects against accidental all-366/400)
    if n_commits > FULL_RUN_LIMIT and not args.yes_full:
        import sys
        sys.exit(f"FULL-RUN LOCK: {n_commits} commits > limit {FULL_RUN_LIMIT}. "
                 f"Re-run with --yes-full to confirm a large judge run.")
    if is_local_backend(args.base_url):
        print(f"[cost] local backend ({args.base_url}) — free, no estimate", file=__import__('sys').stderr)
        return
    import sys
    from cmeval.llm_metrics.prompts import get_evaluation_prompt
    template, _, _ = get_evaluation_prompt("unified", "few-shot-cot")
    enc = _enc_for(args.model)
    ntok = (lambda s: len(enc.encode(s))) if enc else (lambda s: len(s) // 4)
    (p_in, p_out), unknown = price_for(args.model)
    in_tok = sum(ntok(template.format(diff=it["diff"], message=it["message"])) for it in items) * args.reps
    out_tok = len(items) * args.reps * EST_OUTPUT_TOKENS
    est = (in_tok / 1e6 * p_in + out_tok / 1e6 * p_out) * EST_SAFETY
    cap_str = f"${args.max_budget:.2f}" if args.max_budget is not None else "none (provider-enforced)"
    print("\n" + "-" * 64, file=sys.stderr)
    print(f"JUDGE COST ESTIMATE — {args.model}", file=sys.stderr)
    print(f"  commits x sides x reps: {n_commits} x {len(items)//max(1,n_commits)} x {args.reps} "
          f"= {len(items)*args.reps} calls", file=sys.stderr)
    print(f"  input tokens   : ~{in_tok:,}", file=sys.stderr)
    print(f"  output tokens  : ~{out_tok:,} (assumed {EST_OUTPUT_TOKENS}/call, cap 8192)", file=sys.stderr)
    print(f"  price/1M (in/out): ${p_in}/${p_out}" + ("  [UNKNOWN MODEL — conservative]" if unknown else ""), file=sys.stderr)
    print(f"  ESTIMATE (x{EST_SAFETY} safety): ${est:.2f}   budget cap: {cap_str}", file=sys.stderr)
    print("-" * 64, file=sys.stderr)
    if args.max_budget is not None and est > args.max_budget:
        sys.exit(f"ABORT: estimate ${est:.2f} exceeds --max-budget ${args.max_budget:.2f}.")
    if not args.yes:
        try:
            ans = input(f"Proceed and spend ~${est:.2f}? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes"):
            sys.exit("aborted by user (no API calls made).")


def common_kwargs(args):
    return dict(
        commit_message_key="message",
        commit_diff_key="diff",
        openai_model=args.model,
        openai_apikey=args.api_key,
        openai_url=args.base_url,
        num_runs=args.reps,
        openai_temperature=temp_for_model(args.model),
        dimension="unified",
        prompt_strategy="few-shot-cot",
    )


def run_gate(args):
    df = pd.read_csv(COMMITS)
    if args.n:
        df = df.head(args.n).copy()
    print(f"GATE: {len(df)} commits from {COMMITS.name} (diff col git_diff_u3), model={args.model}")

    # RQ1: correlate judge scores on the DEVELOPER messages with human ratings.
    dev = [{"diff": r["git_diff_u3"], "message": r["developer_message"]} for _, r in df.iterrows()]
    # ---- GUARDRAIL: pre-flight cost estimate + confirm + full-run lock (paid backends) ----
    preflight_cost(args, dev, len(df))
    save_dir = str(OUT_DIR / "gate_dev")
    (OUT_DIR / "gate_dev").mkdir(parents=True, exist_ok=True)  # cmeval mkdir-before-override bug
    what, why = evaluate_commits(dev, save_dir=save_dir, **common_kwargs(args))

    hw = df["human_what_on_dev"].tolist()
    hy = df["human_why_on_dev"].tolist()
    # drop rows where the judge failed to return a score
    pairs_w = [(a, b) for a, b in zip(what, hw) if a is not None]
    pairs_y = [(a, b) for a, b in zip(why, hy) if a is not None]
    sw = spearmanr([a for a, _ in pairs_w], [b for _, b in pairs_w])
    sy = spearmanr([a for a, _ in pairs_y], [b for _, b in pairs_y])

    print("\n=== JUDGE FIDELITY GATE (RQ1 reproduction) ===")
    print(f"  n scored What/Why : {len(pairs_w)} / {len(pairs_y)} of {len(df)}")
    print(f"  Spearman What : {sw.correlation:.3f}  (paper: GPT-4 .65 / QwQ ~.60)")
    print(f"  Spearman Why  : {sy.correlation:.3f}  (paper: GPT-4 .78 / QwQ ~.74)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate_result.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "n": len(df),
                "n_scored_what": len(pairs_w),
                "n_scored_why": len(pairs_y),
                "spearman_what": sw.correlation,
                "spearman_why": sy.correlation,
                "reps": args.reps,
            },
            indent=2,
        )
    )
    print(f"  -> {OUT_DIR/'gate_result.json'}")


def run_pilot(args):
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, str(ROOT / "analysis/fidex"))
    from fidex_runner import truncate_diff, _nt  # SAME smart truncator as generation

    # Candidate B (OMEGA) is required; candidate C (OMG) is optional. Both keyed by sha so the
    # comparison is paired (B and C judged against the SAME bounded diff per commit).
    # A (the shipped/human message) is NOT scored: the study question is B-vs-C only.
    bpath = _P(args.candidates)
    B_rows = {c["sha"]: c for c in (json.loads(l) for l in open(bpath))}
    C_rows = {}
    if args.candidates_c:
        cpath = _P(args.candidates_c)
        C_rows = {c["sha"]: c for c in (json.loads(l) for l in open(cpath))}
    # judge only commits present in every requested candidate file
    shas = [s for s in B_rows if (not C_rows or s in C_rows)]
    stem = bpath.stem
    has_c = bool(C_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"pilot_scores_{stem}.jsonl"

    # ---- GUARDRAIL: resume / overwrite protection (don't re-judge or clobber a finished run) ----
    prior_rows = []
    write_mode = "w"
    if out_path.exists() and out_path.stat().st_size > 0:
        if args.resume:
            done = set()
            for l in open(out_path):
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                ok = r.get("B_what") is not None and (not has_c or r.get("C_what") is not None)
                if ok:
                    done.add(r["sha"]); prior_rows.append(r)
            before = len(shas)
            shas = [s for s in shas if s not in done]
            write_mode = "a"
            print(f"[resume] {len(done)} already scored in {out_path.name}; "
                  f"{len(shas)} of {before} remaining", file=__import__('sys').stderr)
            if not shas:
                print("[resume] nothing left to judge — exiting without any API call.",
                      file=__import__('sys').stderr)
                _pilot_summary(prior_rows, has_c, args, out_path)
                return
        elif args.overwrite:
            print(f"[overwrite] replacing existing {out_path.name}", file=__import__('sys').stderr)
        else:
            import sys
            sys.exit(f"REFUSING to overwrite non-empty {out_path} — pass --resume (skip scored, append) "
                     f"or --overwrite (replace). Protects a finished judge run from being re-billed.")

    diff_by_sha = {}
    for l in open(BENCH):
        r = json.loads(l)
        diff_by_sha[r["sha"]] = r["diff"]

    # Bound the diff to the JUDGE's window with the SAME smart truncation used in generation, so the
    # judge sees as much of the real change as fits and every candidate is judged on the identical diff.
    # budget = window - reasoning-output reserve - prompt(few-shot+message) overhead.
    budget = max(512, args.judge_window - args.judge_out_reserve - 1800)
    n_trunc = 0
    jdiff = {}
    for sha in shas:
        d = diff_by_sha[sha]
        if _nt(d) > budget:
            jdiff[sha], cut = truncate_diff(d, budget, "smart")
            n_trunc += cut
        else:
            jdiff[sha] = d
    print(f"JUDGE diff budget {budget} tok (window {args.judge_window}); truncated {n_trunc} commit(s)")

    # judge scores each message vs the (identical, bounded) RAW code diff. A is NOT scored.
    B = [{"diff": jdiff[s], "message": B_rows[s]["candidate_B"]} for s in shas]
    C = [{"diff": jdiff[s], "message": C_rows[s]["candidate_C"]} for s in shas] if has_c else None

    # ---- GUARDRAIL: pre-flight cost estimate + confirm + full-run lock (paid backends) ----
    preflight_cost(args, B + (C or []), len(shas))

    sides = "B,C" if has_c else "B"
    print(f"PILOT: scoring {len(shas)} commits x ({sides}), model={args.model}, reps={args.reps}")
    # cmeval.evaluate_commits mkdir's its DEFAULT save_dir before applying our override, so make ours.
    sb = OUT_DIR / f"pilot_B_{stem}"
    sb.mkdir(parents=True, exist_ok=True)
    bw, by = evaluate_commits(B, save_dir=str(sb), **common_kwargs(args))
    if has_c:
        sc = OUT_DIR / f"pilot_C_{stem}"
        sc.mkdir(parents=True, exist_ok=True)
        cw, cy = evaluate_commits(C, save_dir=str(sc), **common_kwargs(args))

    new_rows = []
    with open(out_path, write_mode) as f:
        for i, s in enumerate(shas):
            row = {
                "sha": s, "repo": B_rows[s].get("repo_full_name"), "tier": B_rows[s].get("tier"),
                "B_what": bw[i], "B_why": by[i],
            }
            if has_c:
                row["C_what"], row["C_why"] = cw[i], cy[i]
            new_rows.append(row)
            f.write(json.dumps(row) + "\n")

    _pilot_summary(prior_rows + new_rows, has_c, args, out_path)


def _pilot_summary(rows, has_c, args, out_path):
    sdf = pd.DataFrame(rows)
    cols = [("B_what", "B What"), ("B_why", "B Why")]
    if has_c:
        cols += [("C_what", "C What"), ("C_why", "C Why")]
    need = ["B_what"] + (["C_what"] if has_c else [])
    scored = sdf.dropna(subset=need)
    print(f"\n=== PILOT SUMMARY ({len(scored)}/{len(sdf)} scored; {args.reps}-rep avg) ===")
    for col, lab in cols:
        print(f"  {lab:8s}: {sdf[col].astype(float).mean():.2f}")
    if has_c:
        # the actual question: does OMG (C) beat OMEGA (B)?  paired over commits both scored
        paired = sdf.dropna(subset=["B_what", "C_what"])
        dw = (paired["C_what"].astype(float) - paired["B_what"].astype(float))
        dy = (paired["C_why"].astype(float) - paired["B_why"].astype(float))
        cw_wins = int((dw > 0).sum()); bw_wins = int((dw < 0).sum()); tw = int((dw == 0).sum())
        print(f"  delta What (C-B): {dw.mean():+.2f}   (C>B {cw_wins}, B>C {bw_wins}, tie {tw})")
        print(f"  delta Why  (C-B): {dy.mean():+.2f}")
    else:
        print("  (no candidate-C given: scored B only, no comparison)")
    if len(scored) < len(sdf):
        print(f"  note: {len(sdf)-len(scored)} commit(s) unscored (diff too long for the judge window / parse fail)")
    print(f"  -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gate", "pilot"], required=True)
    ap.add_argument("--base-url", default=os.getenv("JUDGE_BASE_URL", "http://0.0.0.0:8000/v1"))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY") or os.getenv("JUDGE_API_KEY", "abc123"))
    ap.add_argument("--model", default=os.getenv("JUDGE_MODEL", "Qwen/QwQ-32B-AWQ"))
    ap.add_argument("--reps", type=int, default=3, help="judging repeats to average (use 1 to skip 3x)")
    ap.add_argument("--n", type=int, default=0, help="gate: cap number of commits (0 = all 400)")
    ap.add_argument("--candidates", default=str(FIDEX_OUT),
                    help="pilot: candidate-B jsonl (OMEGA); rows carry candidate_B (A is not scored)")
    ap.add_argument("--candidates-c", default="",
                    help="pilot: optional candidate-C jsonl (OMG); rows carry candidate_C. "
                         "When given, scores A/B/C on the same diff and prints the C-vs-B deltas.")
    ap.add_argument("--judge-window", type=int, default=16384,
                    help="judge context window; diff is smart-truncated to fit it (match the served --max-model-len)")
    ap.add_argument("--judge-out-reserve", type=int, default=8192,
                    help="tokens reserved in the window for the judge's reasoning+JSON output")
    # ---- cost guardrails (ported from generate.py) ----
    ap.add_argument("--yes", action="store_true",
                    help="skip the interactive cost-confirmation prompt (for scripted runs)")
    ap.add_argument("--yes-full", action="store_true",
                    help=f"allow judging more than {FULL_RUN_LIMIT} commits (the full-run lock)")
    ap.add_argument("--resume", action="store_true",
                    help="pilot: skip commits already scored in the output and APPEND (no re-billing)")
    ap.add_argument("--overwrite", action="store_true",
                    help="pilot: allow overwriting a non-empty existing scores file")
    ap.add_argument("--max-budget", type=float, default=None,
                    help="optional local USD cap; if omitted, NO local cap — rely on provider limits. "
                         "Estimate + confirm are always shown. (No in-run kill-switch: cmeval owns the loop.)")
    args = ap.parse_args()
    if args.mode == "gate":
        run_gate(args)
    else:
        run_pilot(args)


if __name__ == "__main__":
    main()
