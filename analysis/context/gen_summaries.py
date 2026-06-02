#!/usr/bin/env python3
"""Generate multi-intent method summaries (MMS / CMMS) on our benchmark with a local SLM.

Few-shot (faithful, default --shots 10): retrieves the top-k nearest TLCodeSum examples from the
matching aspect's pool (analysis/context/out/fewshot_index.pt, built by build_fewshot_index.py) and
builds OMEGA's exact in-context prompt: [system] + k*(user=code, assistant=comment) + [user=query].
--shots 0 = zero-shot (the documented fallback when no example pool is available).

Faithful pieces vendored verbatim from OMEGA (source pointers inline):
  - the 5 aspect system prompts ................... omega/CMG/code_summarizer.py:17-21
  - the query wrapper "Here is the code... Your comment:" .. code_summarizer.py:98
  - the few-shot message layout .................. code_summarizer.py:79-99 (_prepare_messages)
  - the CMMS change-step system prompt + driver ... omega/CMG/CMMS/summarize.py:11-20,105-112
  - the before/after change-list algorithm ........ CMMS/summarize.py:31-102 (_get_changes)
  - the assembled summary-blob layout ............. multi_intent_method_summarization.py:112-297
  - documentation removal ......................... omega/CMG/utils.py:586 (remove_comments)
  - few-shot pool + embedding model ............... find_examples_tlc_training_SUM.py (TLCodeSum)

Per modified method: MMS = 5 before + 5 after = 10 calls; CMMS = 5 before + 1 change-step = 6.
Added-/deleted-only method = 5 calls. (Matches the verified cost model.)

Input : analysis/context/out/code_context_366_truth.jsonl   (verified before/after bodies)
Output: analysis/context/out/summaries_<pipeline>.jsonl     (one row/commit: the context blob)
Use --dry-run to count calls without an endpoint or retrieval (no GPU needed).
"""
import argparse, difflib, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CTX = ROOT / "analysis/context/out/code_context_366_truth.jsonl"
INDEX = ROOT / "analysis/context/out/fewshot_index.pt"
OUTDIR = ROOT / "analysis/context/out"

# ---- vendored verbatim: aspect system prompts (code_summarizer.py:17-21) ----
ZERO = {
    "what":     "You are an expert Java programmer, please describe the functionality of the method in the comment.",
    "property": "You are an expert Java programmer, please describe the asserts properties of the method including pre-conditions or post-conditions of the method in the comment.",
    "why":      "You are an expert Java programmer, please explain the reason why the method is provided or the design rational of the method in the comment.",
    "usage":    "You are an expert Java programmer, please describe the usage or the expected set-up of using the method in the comment.",
    "done":     "You are an expert Java programmer, please describe the implementation details of the method in the comment.",
}
ASPECTS = ["what", "why", "usage", "done", "property"]
LABEL = {"what": "What", "why": "Why", "usage": "How-to-use", "done": "How-it-is-done", "property": "Property"}

def query_msg(body):                                              # code_summarizer.py:98
    return "Here is the code:\n```\n" + body + "\n``` Your comment:"

CMMS_SYS = (                                                      # CMMS/summarize.py:11-20
    "You are a senior Java developer. You will be given a Java function and a list of changes that will be applied to it. "
    "Your task is to identify how applying those changes will affect the function's behavior from the following aspects: \n"
    "What: The changes in what the function does. \n"
    "Why: The reason why a method is provided or the design rationale of the method\n"
    "How-to-use: The usage or the expected set-up of using a method\n"
    "How-it-is-done: How the function does what it does\n"
    "Property: Properties of a method including pre-conditions or post-conditions of a method.\n\n"
    "You will be given the original function, its current behavior from the above aspects, and the changes that will be applied to it. "
)

def remove_comments(java_code):                                  # utils.py:586
    return re.sub(r"//.*?$|/\*.*?\*/", "", java_code, flags=re.DOTALL | re.MULTILINE)

def get_changes(before, after):                                  # CMMS/summarize.py:31-102
    before_lines, after_lines = before.split("\n"), after.split("\n")
    report = [f"{i:3} {line}" for i, line in enumerate(before_lines, 1)]
    diff = list(difflib.unified_diff(before_lines, after_lines, lineterm=""))
    added, removed, oln, nln = [], [], 0, 0
    for line in diff:
        if line.startswith("@@"):
            parts = line.split(" "); oln = int(parts[1].split(",")[0][1:]); nln = int(parts[2].split(",")[0][1:])
        elif line.startswith("+") and not line.startswith("+++"):
            added.append((nln, line[1:])); nln += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed.append((oln, line[1:])); oln += 1
        else:
            oln += 1; nln += 1
    pairs = [(o, n, ol, nl) for (o, ol), (n, nl) in zip(removed, added) if ol != nl]
    for o, n, ol, nl in pairs:
        removed = [x for x in removed if x[0] != o]; added = [x for x in added if x[0] != n]
    changes = [f'Addition: "{l.strip()}" will be added after line {ln-1}' for ln, l in added]
    changes += [f"Removal: Line {ln} will be removed" for ln, l in removed]
    changes += [f'Replacement: "{nl.strip()}" will replace "{ol.strip()}" in line {o}' for o, n, ol, nl in pairs]
    return "\n".join(report) + "\n\n" + "\n".join(changes)

HEADER = ("Here are the summaries for all changed methods in this git diff in the commit url. "
          "For each method's before and after change versions, the summaries summarize it from five different perspectives: \n\n"
          "What: Describes the functionality of a method\n"
          "Why: Explains the reason why a method is provided or the design rationale of the method\n"
          "How-to-use: Describes the usage or the expected set-up of using a method\n"
          "How-it-is-done: Describes the implementation details of a method\n"
          "Property: Asserts properties of a method including pre-conditions or post-conditions of a method\n\n")

def kind(m):
    b, a = m.get("before_body"), m.get("after_body")
    return "modified" if (b and a) else ("added" if a else "deleted")

# ------------------------------------------------------------------ few-shot retrieval
class FewShot:
    def __init__(self, shots):
        import torch
        from sentence_transformers import SentenceTransformer
        self.torch = torch
        self.shots = shots
        dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 1e9 > 1.2 else "cpu"
        print(f"few-shot retrieval: loading index + embedder on {dev}", file=sys.stderr)
        self.idx = torch.load(INDEX)
        self.model = SentenceTransformer("flax-sentence-embeddings/st-codesearch-distilroberta-base", device=dev)
        self._cache = {}

    def _emb(self, body):
        if body not in self._cache:
            self._cache[body] = self.model.encode(body, convert_to_tensor=True, normalize_embeddings=True)
        return self._cache[body]

    def pairs(self, body, aspect):
        from sentence_transformers import util
        pool = self.idx[aspect]
        scores = util.cos_sim(self._emb(body), pool["emb"].to(self._emb(body).device))[0]
        k = min(self.shots, len(pool["codes"]))
        top = self.torch.topk(scores, k=k).indices.tolist()
        return [(pool["codes"][i], pool["comments"][i]) for i in top]

def aspect_messages(aspect, body, fs):
    msgs = [{"role": "system", "content": ZERO[aspect]}]
    if fs is not None and fs.shots > 0:
        for code, comment in fs.pairs(body, aspect):
            msgs.append({"role": "user", "content": query_msg(code)})
            msgs.append({"role": "assistant", "content": comment})
    msgs.append({"role": "user", "content": query_msg(body)})
    return msgs

# ------------------------------------------------------------------ endpoint
import threading
USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "too_long": 0, "errors": 0}
_ULOCK = threading.Lock()

def make_caller(args):
    from openai import OpenAI, BadRequestError
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    def call(messages, max_tokens):
        try:
            r = client.chat.completions.create(model=args.model, messages=messages,
                                               temperature=0, max_tokens=max_tokens)
            u = r.usage
            with _ULOCK:
                USAGE["calls"] += 1
                if u:
                    USAGE["prompt_tokens"] += u.prompt_tokens
                    USAGE["completion_tokens"] += u.completion_tokens
            return r.choices[0].message.content
        except BadRequestError as e:                              # faithful to code_summarizer.py:112-117
            msg = (e.body or {}).get("message", "") if hasattr(e, "body") else str(e)
            if "context length" in msg or "maximum context" in msg:
                with _ULOCK:
                    USAGE["calls"] += 1; USAGE["too_long"] += 1
                return "Method is too long to summarize"
            with _ULOCK:
                USAGE["errors"] += 1
            raise
    return call

# ------------------------------------------------------------------ task specs
def build_specs(records, pipeline, strip_docs):
    """aspect_specs: (tid, side, aspect, body). change_specs: (cid, before_body, after_body)."""
    aspect_specs, change_specs = [], []
    for rec in records:
        sha = rec["sha"]
        for mi, m in enumerate(rec["methods"]):
            k = kind(m)
            before, after = m.get("before_body"), m.get("after_body")
            def add(side, raw):
                body = remove_comments(raw) if strip_docs else raw
                for asp in ASPECTS:
                    aspect_specs.append((("A", sha, mi, side, asp), side, asp, body))
            if k == "added":
                add("after", after)
            elif k == "deleted":
                add("before", before)
            else:
                add("before", before)
                if pipeline == "mms":
                    add("after", after)
                else:
                    bbody = remove_comments(before) if strip_docs else before
                    abody = remove_comments(after) if strip_docs else after
                    change_specs.append((("C", sha, mi), bbody, abody))
    return aspect_specs, change_specs

def run_concurrent(tasks, call, workers, label):
    """tasks: list of (tid, messages, max_tokens) -> {tid: text}."""
    out = {}
    if not tasks:
        return out
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(call, msgs, mt): tid for tid, msgs, mt in tasks}
        for fut in as_completed(futs):
            tid = futs[fut]
            try:
                out[tid] = fut.result()
            except Exception as e:
                out[tid] = f"[error: {e}]"
            done += 1
            if done % 200 == 0 or done == len(tasks):
                print(f"  {label}: {done}/{len(tasks)}", file=sys.stderr)
    return out

def summary_block(get, sha, mi, side):
    return "\n".join(f"{LABEL[a]}: " + (get(("A", sha, mi, side, a)) or "").strip() for a in ASPECTS)

def assemble(records, pipeline, aspect_out, change_out):
    rows = []; g = aspect_out.get
    for rec in records:
        sha = rec["sha"]; ans = HEADER; ncalls = 0
        for mi, m in enumerate(rec["methods"]):
            k = kind(m); name = m["name"]
            if k == "added":
                ans += f"Method {name} is newly added by this git diff.\nIts summaries are: \n"
                ans += summary_block(g, sha, mi, "after") + "\n\n"; ncalls += 5
            elif k == "deleted":
                ans += f"\n\nMethod {name} is deleted by this git diff.\nIts summaries are: \n"
                ans += summary_block(g, sha, mi, "before") + "\n\n"; ncalls += 5
            else:
                ans += f"Method {name} is modified by this git diff.\n"
                ans += "The method summaries before the commit are:\n"
                ans += summary_block(g, sha, mi, "before") + "\n\n"; ncalls += 5
                if pipeline == "mms":
                    ans += "The method summaries after the commit are:\n"
                    ans += summary_block(g, sha, mi, "after") + "\n\n"; ncalls += 5
                else:
                    ans += (change_out.get(("C", sha, mi)) or "").strip() + "\n\n"; ncalls += 1
        rows.append({"sha": sha, "repo": rec["repo"], "pipeline": pipeline,
                     "n_methods": len(rec["methods"]), "n_calls": ncalls,
                     "changed_method_summaries": ans})
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=["mms", "cmms"], required=True)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shas", default="")
    ap.add_argument("--shots", type=int, default=10, help="few-shot exemplars per aspect (0=zero-shot)")
    ap.add_argument("--strip-docs", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--base-url", default=os.getenv("SLM_BASE_URL", "http://0.0.0.0:8001/v1"))
    ap.add_argument("--api-key", default="lm-studio")
    ap.add_argument("--model", default=os.getenv("SLM_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    records = [json.loads(l) for l in open(CTX)]
    if args.shas:
        want = set(args.shas.split(",")); records = [r for r in records if r["sha"] in want]
    elif not args.all:
        records = records[: (args.limit or 5)]
    strip = {"auto": args.pipeline == "cmms", "yes": True, "no": False}[args.strip_docs]

    aspect_specs, change_specs = build_specs(records, args.pipeline, strip)
    print(f"pipeline={args.pipeline} commits={len(records)} strip_docs={strip} shots={args.shots}")
    print(f"  aspect calls={len(aspect_specs)}  change-step calls={len(change_specs)}  TOTAL={len(aspect_specs)+len(change_specs)}")
    if args.dry_run:
        print("dry-run: no endpoint / no retrieval."); return

    fs = FewShot(args.shots) if args.shots > 0 else None
    call = make_caller(args)

    aspect_tasks = [(tid, aspect_messages(asp, body, fs), 30) for tid, side, asp, body in aspect_specs]
    aspect_out = run_concurrent(aspect_tasks, call, args.workers, "aspects")

    change_tasks = []
    for cid, bbody, abody in change_specs:
        _, sha, mi = cid
        bsum = summary_block(aspect_out.get, sha, mi, "before")
        user = get_changes(bbody, abody) + "\n\n" + bsum + \
               "\n\nNow, please tell me how each aspect of the method will change after the changes are applied."
        change_tasks.append((cid, [{"role": "system", "content": CMMS_SYS}, {"role": "user", "content": user}], 1000))
    change_out = run_concurrent(change_tasks, call, args.workers, "change-steps")

    rows = assemble(records, args.pipeline, aspect_out, change_out)
    out = OUTDIR / (args.out or f"summaries_{args.pipeline}.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    stats = {"pipeline": args.pipeline, "model": args.model, "shots": args.shots,
             "commits": len(rows),
             "llm_calls": USAGE["calls"], "too_long": USAGE["too_long"], "errors": USAGE["errors"],
             "prompt_tokens": USAGE["prompt_tokens"], "completion_tokens": USAGE["completion_tokens"],
             "total_tokens": USAGE["prompt_tokens"] + USAGE["completion_tokens"]}
    statf = OUTDIR / f"summaries_{args.pipeline}.stats.json"
    json.dump(stats, open(statf, "w"), indent=2)
    print(f"wrote {len(rows)} commits -> {out}")
    print(f"STATS {json.dumps(stats)}")
    print(f"  llm_calls={stats['llm_calls']:,}  prompt_tok={stats['prompt_tokens']:,}  "
          f"completion_tok={stats['completion_tokens']:,}  total_tok={stats['total_tokens']:,}"
          f"  (too_long={stats['too_long']}, errors={stats['errors']})")

if __name__ == "__main__":
    main()
