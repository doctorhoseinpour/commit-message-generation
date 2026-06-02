#!/usr/bin/env python3
"""
COMPARATIVE (pairwise) LLM-judge — EXPLORATORY side-judge, NOT the Zeng-validated protocol.

Unlike run_judge.py (which scores each message in ISOLATION, pointwise, the paper-validated way),
this judge puts candidate B (OMEGA) and candidate C (OMG) in the SAME prompt and asks the model to:
  - score each message on What (0-4) and Why (0-4), AND
  - state an overall preference (Message 1 / Message 2 / tie) with a one-line reason.

WHY a separate judge: the pointwise judge saturates (almost everything -> 4), so it can't rank two
good messages. Forcing both into one prompt makes the judge DISCRIMINATE. The cost: pairwise is the
setting where SELF-PREFERENCE BIAS is STRONGEST (Panickssery 2024; MT-Bench). With a gpt-4o judge and
a gpt-4o-generated C, expect this judge to lean toward C *more* than the pointwise one. So:
  - treat results as EXPLORATORY, never the headline while the judge shares C's family;
  - comparing pointwise vs pairwise deltas actually MEASURES that bias.

Blinding: B and C are presented as "Message 1 / Message 2" in a RANDOMIZED per-commit order (seeded,
reproducible); a key records which is which. Single pass (position bias is averaged across commits,
not removed within each — a known limitation chosen for cost).

Diff handling + cost guardrails mirror run_judge.py (same smart truncation; estimate/confirm/
resume/overwrite/full-run-lock; --max-budget defaults to None = provider-enforced).
"""
import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import pandas as pd
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/aidev/build/curated_benchmark.jsonl"
OUT_DIR = Path(__file__).resolve().parent / "out"

# ---- cost guardrails (same table/logic as run_judge.py) ----
PRICING = {"gpt-4o": (2.50, 10.00), "gpt-4o-mini": (0.15, 0.60),
           "gpt-4-turbo": (10.00, 30.00), "gpt-4-0613": (30.00, 60.00)}
PRICE_UNKNOWN = (30.00, 60.00)
EST_OUTPUT_TOKENS = 400          # per-msg scores + preference + one-line reason
EST_SAFETY = 1.30
FULL_RUN_LIMIT = 60


def temp_for_model(model):
    return 0.25 if model.lower().startswith(("gpt-", "o1", "o3")) else 0.0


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


# ---- the comparative prompt (NOT from cmeval; this is our exploratory design) ----
PAIRWISE_PROMPT = """You are an experienced software engineer comparing two candidate commit messages \
written for the SAME code change. Evaluate them against the git diff on two dimensions.

## Dimensions
- What: how accurately the message captures the changes made in the code.
- Why: how well the message explains the rationale behind the change.

Score each message on each dimension from 0 to 4:
- 0 (Poor) 1 (Marginal) 2 (Acceptable) 3 (Good) 4 (Excellent)

Then state which message you PREFER overall (or a tie), and give a one-line reason.
Assess objectively; do not favor a message for being longer or more verbose.

## Response Format
Return ONLY a valid JSON object:
```json
{{
    "reason": "<one line comparing them>",
    "message_1": {{"What": <0-4>, "Why": <0-4>}},
    "message_2": {{"What": <0-4>, "Why": <0-4>}},
    "preference": "<message_1 | message_2 | tie>"
}}
```

## The Git Diff:
```diff
{diff}
```

## Message 1:
```plaintext
{m1}
```

## Message 2:
```plaintext
{m2}
```

## Response (only the json object):
"""


def parse_response(raw):
    if raw is None:
        return None
    txt = raw.strip()
    data = None
    try:
        data = json.loads(txt)
    except Exception:
        m = re.search(r"```json\s*(\{.*?\})\s*```", txt, re.DOTALL) or re.search(r"(\{.*\})", txt, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(1))
            except Exception:
                return None
    if not isinstance(data, dict):
        return None
    for k in ("message_1", "message_2", "preference"):
        if k not in data:
            return None
    return data


def preflight_cost(args, prompts, n_commits):
    if n_commits > FULL_RUN_LIMIT and not args.yes_full:
        sys.exit(f"FULL-RUN LOCK: {n_commits} commits > limit {FULL_RUN_LIMIT}. Re-run with --yes-full.")
    if is_local_backend(args.base_url):
        print(f"[cost] local backend ({args.base_url}) — free, no estimate", file=sys.stderr)
        return
    enc = _enc_for(args.model)
    ntok = (lambda s: len(enc.encode(s))) if enc else (lambda s: len(s) // 4)
    (p_in, p_out), unknown = price_for(args.model)
    in_tok = sum(ntok(p) for p in prompts)
    out_tok = len(prompts) * EST_OUTPUT_TOKENS
    est = (in_tok / 1e6 * p_in + out_tok / 1e6 * p_out) * EST_SAFETY
    cap = f"${args.max_budget:.2f}" if args.max_budget is not None else "none (provider-enforced)"
    print("\n" + "-" * 64, file=sys.stderr)
    print(f"PAIRWISE JUDGE COST ESTIMATE — {args.model}", file=sys.stderr)
    print(f"  commits (=calls): {len(prompts)}", file=sys.stderr)
    print(f"  input tokens  : ~{in_tok:,}", file=sys.stderr)
    print(f"  output tokens : ~{out_tok:,} (assumed {EST_OUTPUT_TOKENS}/call)", file=sys.stderr)
    print(f"  price/1M (in/out): ${p_in}/${p_out}" + ("  [UNKNOWN MODEL]" if unknown else ""), file=sys.stderr)
    print(f"  ESTIMATE (x{EST_SAFETY} safety): ${est:.2f}   budget cap: {cap}", file=sys.stderr)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, help="candidate-B jsonl (OMEGA), rows carry candidate_B")
    ap.add_argument("--candidates-c", required=True, help="candidate-C jsonl (OMG), rows carry candidate_C")
    ap.add_argument("--model", default=os.getenv("JUDGE_MODEL", "gpt-4o"))
    ap.add_argument("--base-url", default=os.getenv("JUDGE_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY") or os.getenv("JUDGE_API_KEY", ""))
    ap.add_argument("--judge-window", type=int, default=16384)
    ap.add_argument("--judge-out-reserve", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42, help="seed for the blinded B/C order assignment")
    ap.add_argument("--out", default="pairwise_scores.jsonl")
    ap.add_argument("--max-retries", type=int, default=8)
    ap.add_argument("--req-timeout", type=float, default=120.0)
    # guardrails
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--yes-full", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-budget", type=float, default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "analysis/fidex"))
    from fidex_runner import truncate_diff, _nt

    B_rows = {c["sha"]: c for c in (json.loads(l) for l in open(args.candidates))}
    C_rows = {c["sha"]: c for c in (json.loads(l) for l in open(args.candidates_c))}
    shas = [s for s in B_rows if s in C_rows]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / args.out
    key_path = OUT_DIR / (Path(args.out).stem + "_key.json")

    # resume / overwrite protection
    prior, write_mode = [], "w"
    if out_path.exists() and out_path.stat().st_size > 0:
        if args.resume:
            done = set()
            for l in open(out_path):
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                if r.get("preference") is not None:
                    done.add(r["sha"]); prior.append(r)
            before = len(shas)
            shas = [s for s in shas if s not in done]
            write_mode = "a"
            print(f"[resume] {len(done)} already judged; {len(shas)} of {before} remaining", file=sys.stderr)
            if not shas:
                print("[resume] nothing left — exiting without any API call.", file=sys.stderr)
                summarize(prior, out_path); return
        elif args.overwrite:
            print(f"[overwrite] replacing {out_path.name}", file=sys.stderr)
        else:
            sys.exit(f"REFUSING to overwrite non-empty {out_path} — pass --resume or --overwrite.")

    # diffs + same smart truncation as run_judge.py
    diff_by_sha = {r["sha"]: r["diff"] for r in (json.loads(l) for l in open(BENCH))}
    budget = max(512, args.judge_window - args.judge_out_reserve - 1800)
    n_trunc = 0
    jdiff = {}
    for s in shas:
        d = diff_by_sha[s]
        if _nt(d) > budget:
            jdiff[s], cut = truncate_diff(d, budget, "smart"); n_trunc += cut
        else:
            jdiff[s] = d
    print(f"JUDGE diff budget {budget} tok; truncated {n_trunc} commit(s)", file=sys.stderr)

    # blinded, randomized order per commit (seeded)
    rng = random.Random(args.seed)
    order = {}          # sha -> ("B","C") or ("C","B")  meaning (message_1_is, message_2_is)
    prompts_by_sha = {}
    for s in shas:
        bmsg = B_rows[s]["candidate_B"]; cmsg = C_rows[s]["candidate_C"]
        if rng.random() < 0.5:
            m1, m2, mp = bmsg, cmsg, ("B", "C")
        else:
            m1, m2, mp = cmsg, bmsg, ("C", "B")
        order[s] = mp
        prompts_by_sha[s] = PAIRWISE_PROMPT.format(diff=jdiff[s], m1=m1, m2=m2)

    preflight_cost(args, [prompts_by_sha[s] for s in shas], len(shas))

    client = OpenAI(base_url=args.base_url, api_key=args.api_key or "none",
                    max_retries=args.max_retries, timeout=args.req_timeout)
    temp = temp_for_model(args.model)

    new_rows = []
    with open(out_path, write_mode) as f:
        for i, s in enumerate(shas, 1):
            try:
                resp = client.chat.completions.create(
                    model=args.model, temperature=temp,
                    messages=[{"role": "user", "content": prompts_by_sha[s]}])
                raw = resp.choices[0].message.content
                data = parse_response(raw)
            except Exception as e:
                data = None; raw = f"ERROR: {e!r}"
            row = {"sha": s, "repo": B_rows[s].get("repo_full_name"), "tier": B_rows[s].get("tier"),
                   "order": order[s]}  # (msg1_is, msg2_is)
            if data is None:
                row.update({"preference": None, "B_what": None, "B_why": None,
                            "C_what": None, "C_why": None, "raw": raw[:500]})
            else:
                m1who, m2who = order[s]
                sc = {m1who: data["message_1"], m2who: data["message_2"]}
                pref_raw = str(data.get("preference", "")).lower()
                pref = {"message_1": m1who, "message_2": m2who}.get(pref_raw, "tie")
                row.update({
                    "preference": pref,                         # de-blinded: "B" / "C" / "tie"
                    "reason": data.get("reason", ""),
                    "B_what": sc["B"].get("What"), "B_why": sc["B"].get("Why"),
                    "C_what": sc["C"].get("What"), "C_why": sc["C"].get("Why"),
                })
            new_rows.append(row)
            f.write(json.dumps(row) + "\n"); f.flush()
            pr = row.get("preference")
            print(f"  [{i}/{len(shas)}] {s[:8]} pref={pr}", file=sys.stderr)

    # save the blinding key (audit trail)
    key_path.write_text(json.dumps({s: {"message_1": order[s][0], "message_2": order[s][1]} for s in shas}, indent=2))
    summarize(prior + new_rows, out_path)
    print(f"  blinding key -> {key_path}", file=sys.stderr)


def summarize(rows, out_path):
    df = pd.DataFrame(rows)
    scored = df[df["preference"].notna()]
    print(f"\n=== PAIRWISE SUMMARY ({len(scored)}/{len(df)} judged) ===")
    for col, lab in [("B_what", "B What"), ("B_why", "B Why"), ("C_what", "C What"), ("C_why", "C Why")]:
        if col in df:
            print(f"  {lab:8s}: {df[col].astype(float).mean():.2f}")
    if "preference" in df and len(scored):
        pc = scored["preference"].value_counts().to_dict()
        print(f"  preference: C={pc.get('C',0)}  B={pc.get('B',0)}  tie={pc.get('tie',0)}  (n={len(scored)})")
        paired = scored.dropna(subset=["B_what", "C_what"])
        if len(paired):
            dw = paired["C_what"].astype(float) - paired["B_what"].astype(float)
            dy = paired["C_why"].astype(float) - paired["B_why"].astype(float)
            print(f"  delta What (C-B): {dw.mean():+.2f}   delta Why (C-B): {dy.mean():+.2f}")
    print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
