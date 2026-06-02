#!/usr/bin/env python3
"""Generate changed-class functionality summaries on our benchmark with a local SLM.

Faithful to OMEGA's zero-shot class summarizer (the OMG retrieval/DeepLake path is simplified to the
same zero-shot call — documented deviation; it only matters for classes too long to fit, which we fall
back on anyway). Vendored verbatim (source pointers inline):
  - system template ...... omega/CMG/class_summarization/class_summarizer.py:23-31 (zeroshot_template)
  - human/query + verb rule .......................................... class_summarizer.py:35-42
  - max_tokens=50, stop=["\\n"] ...................................... class_summarizer.py:52-57
  - documentation removal (B/OMEGA only) ............................ omega/CMG/utils.py:586
  - per-class blob layout "{name}: {summary}" ...................... class_summarizer_enhanced.py:330-353

1 LLM call per changed class. strip-docs=yes -> B (CMMS/OMEGA); =no -> C (MMS/OMG).
Input : analysis/context/out/code_context_366_truth.jsonl  (class bodies)
Output: analysis/context/out/summaries_class_<tag>.jsonl    (one row/commit: changed_class_functionality_summary)
"""
import argparse, json, os, re, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CTX = ROOT / "analysis/context/out/code_context_366_truth.jsonl"
OUTDIR = ROOT / "analysis/context/out"

# ---- vendored verbatim (class_summarizer.py:23-31, 35-42) ----
SYS = (
    "You are an expert Java programmer. Whenever I send you a Java class, you should give me a one-line "
    "answer about what its main functionality is in less than 20 words.\n"
    "Your answer must begin with a verb such as 'Creates', 'Handles', 'Initializes', etc.\n"
    "Write your answer to the point and avoid any introductory phrases.\n"
)
def user_msg(body):
    return ("What is the main functionality of the below Java class in a few words?\n```"
            + body + "\n```\n\nYour answer: (MUST START WITH A VERB)")

NO_CLASS = ("The code changes in this git diff are not located within any class body. "
            "They might be either import statement or comment changes.")
TOO_LONG = "Class is too long to summarize"

def remove_comments(java):                                       # utils.py:586
    return re.sub(r"//.*?$|/\*.*?\*/", "", java, flags=re.DOTALL | re.MULTILINE)

USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "too_long": 0, "errors": 0}
_L = threading.Lock()

def make_caller(args):
    from openai import OpenAI, BadRequestError
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    def call(body):
        try:
            r = client.chat.completions.create(
                model=args.model, temperature=0, max_tokens=50, stop=["\n"],
                messages=[{"role": "system", "content": SYS}, {"role": "user", "content": user_msg(body)}])
            u = r.usage
            with _L:
                USAGE["calls"] += 1
                if u:
                    USAGE["prompt_tokens"] += u.prompt_tokens
                    USAGE["completion_tokens"] += u.completion_tokens
            return (r.choices[0].message.content or "").strip(' "')
        except BadRequestError as e:
            msg = (e.body or {}).get("message", "") if hasattr(e, "body") else str(e)
            if "context length" in msg or "maximum context" in msg:
                with _L:
                    USAGE["calls"] += 1; USAGE["too_long"] += 1
                return TOO_LONG
            with _L:
                USAGE["errors"] += 1
            raise
    return call

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strip-docs", choices=["yes", "no"], required=True, help="yes=B/OMEGA, no=C/OMG")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shas", default="")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--base-url", default=os.getenv("SLM_BASE_URL", "http://0.0.0.0:8001/v1"))
    ap.add_argument("--api-key", default="lm-studio")
    ap.add_argument("--model", default=os.getenv("SLM_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    strip = args.strip_docs == "yes"

    records = [json.loads(l) for l in open(CTX)]
    if args.shas:
        want = set(args.shas.split(",")); records = [r for r in records if r["sha"] in want]
    elif not args.all:
        records = records[: (args.limit or 5)]

    # one task per changed class
    specs = []  # (tid=(sha, ci), body)
    for rec in records:
        for ci, c in enumerate(rec["classes"]):
            body = remove_comments(c["body"]) if strip else c["body"]
            specs.append(((rec["sha"], ci), body))
    print(f"strip_docs={strip} commits={len(records)} classes={len(specs)}  -> {len(specs)} LLM calls")
    if args.dry_run:
        print("dry-run: no endpoint."); return

    call = make_caller(args)
    out_map = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(call, body): tid for tid, body in specs}
        done = 0
        for fut in as_completed(futs):
            tid = futs[fut]
            try:
                out_map[tid] = fut.result()
            except Exception as e:
                out_map[tid] = f"[error: {e}]"
            done += 1
            if done % 200 == 0 or done == len(specs):
                print(f"  classes: {done}/{len(specs)}", file=sys.stderr)

    rows = []
    for rec in records:
        if not rec["classes"]:
            blob = NO_CLASS
        else:
            lines = ["The summaries of the changed classes are described as follows:"]
            for ci, c in enumerate(rec["classes"]):
                lines.append(f"{c['name']}: {(out_map.get((rec['sha'], ci)) or '').strip()}")
            blob = "\n".join(lines)
        rows.append({"sha": rec["sha"], "repo": rec["repo"], "strip_docs": strip,
                     "n_classes": len(rec["classes"]), "changed_class_functionality_summary": blob})

    tag = "omega" if strip else "omg"
    out = OUTDIR / (args.out or f"summaries_class_{tag}.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    stats = {"strip_docs": strip, "model": args.model, "commits": len(rows),
             "llm_calls": USAGE["calls"], "too_long": USAGE["too_long"], "errors": USAGE["errors"],
             "prompt_tokens": USAGE["prompt_tokens"], "completion_tokens": USAGE["completion_tokens"],
             "total_tokens": USAGE["prompt_tokens"] + USAGE["completion_tokens"]}
    json.dump(stats, open(OUTDIR / f"summaries_class_{tag}.stats.json", "w"), indent=2)
    print(f"wrote {len(rows)} commits -> {out}")
    print(f"STATS {json.dumps(stats)}")

if __name__ == "__main__":
    main()
