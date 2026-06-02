#!/usr/bin/env python3
"""
Stage A of the OMG/OMEGA context build: fetch the changed .java files (before & after) and extract
the CHANGED methods + classes with tree-sitter. This feeds the MMS/CMMS summary step.

Fast by design: no heavy clones. Before/after file contents come from raw.githubusercontent.com
(no auth, parallel); the parent SHA per commit comes from the GitHub API (cached). Everything is
cached on disk, so re-runs are incremental/instant. Set GH_TOKEN for the full 366 (the API parent-
SHA lookups exceed GitHub's 60/hr unauthenticated cap above ~50 commits; raw file fetches are uncapped).

Output: analysis/context/out/code_context.jsonl — one record per commit:
  {sha, repo, methods:[{file,name,before_body,after_body}], classes:[{file,name,body}]}
where `before_body`/`after_body` is None for added/deleted methods.

Usage:
  .venv/bin/python analysis/context/build_code_context.py --per-tier 6        # the seeded pilot 24
  GH_TOKEN=... .venv/bin/python analysis/context/build_code_context.py --all   # full 366
"""
import argparse, hashlib, json, os, re, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
import tree_sitter_java as tsj
from tree_sitter import Language, Parser

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/aidev/build/curated_benchmark.jsonl"
OUTDIR = Path(__file__).resolve().parent / "out"
CACHE = Path(__file__).resolve().parent / "cache"
GH_TOKEN = os.getenv("GH_TOKEN") or os.getenv("GITHUB_API_TOKEN") or os.getenv("GITHUB_TOKEN")
JAVA = Language(tsj.language())

sys.path.insert(0, str(ROOT / "analysis/fidex"))
from fidex_runner import stratified_sample  # identical seeded sampling as the generation pilot

_SESS = requests.Session()
_MISSING = "\0MISSING"
_thread = threading.local()


def parser():
    if not hasattr(_thread, "p"):
        try:
            _thread.p = Parser(JAVA)
        except Exception:
            _thread.p = Parser(); _thread.p.language = JAVA
    return _thread.p


# ------------------------------------------------------------------ fetching
def gh_headers():
    h = {"Accept": "application/vnd.github+json"}
    if GH_TOKEN:
        h["Authorization"] = f"Bearer {GH_TOKEN}"
    return h


def parent_sha(repo, sha, cache, lock):
    key = f"{repo}@{sha}"
    with lock:
        if key in cache:
            return cache[key]
    r = _SESS.get(f"https://api.github.com/repos/{repo}/commits/{sha}", headers=gh_headers(), timeout=30)
    v = None
    if r.status_code == 200:
        ps = r.json().get("parents") or []
        v = ps[0]["sha"] if ps else None
    with lock:
        cache[key] = v
    return v


def _cpath(repo, sha, path):
    h = hashlib.md5(f"{repo}@{sha}@{path}".encode()).hexdigest()
    return CACHE / "files" / h[:2] / h


def fetch_file(repo, sha, path):
    if not sha:
        return None
    cp = _cpath(repo, sha, path)
    if cp.exists():
        txt = cp.read_text(errors="replace")
        return None if txt == _MISSING else txt
    r = _SESS.get(f"https://raw.githubusercontent.com/{repo}/{sha}/{path}", timeout=30)
    cp.parent.mkdir(parents=True, exist_ok=True)
    if r.status_code == 200:
        cp.write_text(r.text)
        return r.text
    cp.write_text(_MISSING)
    return None


# ------------------------------------------------------------------ parsing
METHOD_KINDS = {"method_declaration", "constructor_declaration"}
TYPE_KINDS = {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}


def parse_units(code):
    """Return (methods, classes); each item = {name, start, end, text} with 1-based line ranges."""
    if not code:
        return [], []
    b = code.encode("utf8")
    tree = parser().parse(b)
    methods, classes, stack = [], [], []

    def name_of(n):
        nm = n.child_by_field_name("name")
        return b[nm.start_byte:nm.end_byte].decode("utf8", "replace") if nm else "?"

    def text_of(n):
        return b[n.start_byte:n.end_byte].decode("utf8", "replace")

    def walk(n):
        pushed = False
        if n.type in TYPE_KINDS:
            cn = name_of(n)
            classes.append({"name": cn, "start": n.start_point[0] + 1, "end": n.end_point[0] + 1, "text": text_of(n)})
            stack.append(cn); pushed = True
        elif n.type in METHOD_KINDS:
            params = n.child_by_field_name("parameters")
            pc = sum(1 for c in params.children if c.type in ("formal_parameter", "spread_parameter")) if params else 0
            qn = ".".join(stack + [name_of(n)]) + f"#{pc}"
            methods.append({"name": qn, "start": n.start_point[0] + 1, "end": n.end_point[0] + 1, "text": text_of(n)})
        for c in n.children:
            walk(c)
        if pushed:
            stack.pop()

    walk(tree.root_node)
    return methods, classes


def changed_lines(patch):
    """(added_new_side, removed_old_side) line-number sets from a unified-diff patch."""
    added, removed, new_ln, old_ln = set(), set(), 0, 0
    for line in (patch or "").splitlines():
        m = re.match(r"@@ -(\d+),?(\d*) \+(\d+),?(\d*) @@", line)
        if m:
            old_ln, new_ln = int(m.group(1)), int(m.group(3))
            continue
        if line.startswith("+") and not line.startswith("+++"):
            added.add(new_ln); new_ln += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed.add(old_ln); old_ln += 1
        elif not line.startswith("\\"):
            new_ln += 1; old_ln += 1
    return added, removed


def _hit(u, lines):
    return any(u["start"] <= l <= u["end"] for l in lines)


# ------------------------------------------------------------------ per commit
def process_commit(rec, parents_cache, lock, estimate=False):
    repo, sha = rec["repo_full_name"], rec["sha"]
    # estimate mode: count changed methods/classes from the AFTER file only (no parent SHA -> no
    # GitHub API -> no token needed). Misses delete-only methods (rare) but fine for sizing.
    par = None if estimate else parent_sha(repo, sha, parents_cache, lock)
    methods, classes = [], []
    for f in rec["changed_files"]:
        path = f["filename"]
        if not path.endswith(".java"):
            continue
        status, patch = f["status"], f.get("patch") or ""
        after = fetch_file(repo, sha, path) if status != "removed" else None
        before = fetch_file(repo, par, path) if (status != "added" and par) else None
        a_m, a_c = parse_units(after)
        b_m, b_c = parse_units(before)
        added, removed = changed_lines(patch)

        a_by, b_by, seen = {m["name"]: m for m in a_m}, {m["name"]: m for m in b_m}, set()
        for m in a_m:
            if _hit(m, added):
                bm = b_by.get(m["name"])
                methods.append({"file": path, "name": m["name"],
                                "before_body": bm["text"] if bm else None, "after_body": m["text"]})
                seen.add(m["name"])
        for m in b_m:
            if m["name"] in seen or not _hit(m, removed):
                continue
            am = a_by.get(m["name"])
            methods.append({"file": path, "name": m["name"],
                            "before_body": m["text"], "after_body": am["text"] if am else None})
            seen.add(m["name"])

        cls = {}
        for c in a_c:
            if _hit(c, added):
                cls[c["name"]] = {"file": path, "name": c["name"], "body": c["text"]}
        for c in b_c:
            if _hit(c, removed) and c["name"] not in cls:
                cls[c["name"]] = {"file": path, "name": c["name"], "body": c["text"]}
        classes.extend(cls.values())

    return {"sha": sha, "repo": repo, "n_java_files": sum(1 for f in rec["changed_files"] if f["filename"].endswith(".java")),
            "parent": par, "n_changed_methods": len(methods), "n_changed_classes": len(classes),
            "methods": methods, "classes": classes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-tier", type=int, default=6)
    ap.add_argument("--shas", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--estimate", action="store_true",
                    help="size-only: count changed methods/classes from after-files (no parent SHA / no GH token)")
    ap.add_argument("--out", default="code_context.jsonl")
    args = ap.parse_args()

    records = [json.loads(l) for l in open(BENCH)]
    if args.shas:
        want = set(args.shas.split(","))
        sel = [r for r in records if r["sha"] in want]
    elif args.all:
        sel = records
    else:
        sel = stratified_sample(records, args.per_tier)

    if len(sel) > 50 and not GH_TOKEN and not args.estimate:
        print(f"WARNING: {len(sel)} commits without GH_TOKEN — GitHub's 60/hr unauthenticated cap will throttle "
              f"parent-SHA lookups. Set GH_TOKEN, or use --estimate (after-files only, no token).", file=sys.stderr)

    CACHE.mkdir(parents=True, exist_ok=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    pfile = CACHE / "parents.json"
    parents_cache = json.loads(pfile.read_text()) if pfile.exists() else {}
    lock = threading.Lock()

    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_commit, r, parents_cache, lock, args.estimate): r["sha"] for r in sel}
        for i, fut in enumerate(as_completed(futs), 1):
            sha = futs[fut]
            try:
                results[sha] = fut.result()
                rc = results[sha]
                print(f"[{i}/{len(sel)}] {rc['repo']}@{sha[:8]}  methods={rc['n_changed_methods']} classes={rc['n_changed_classes']}")
            except Exception as e:
                print(f"ERROR {sha[:8]}: {e}", file=sys.stderr)

    pfile.write_text(json.dumps(parents_cache))
    out_path = OUTDIR / args.out
    with open(out_path, "w") as fo:
        for r in sel:  # preserve sampled order
            if r["sha"] in results:
                fo.write(json.dumps(results[r["sha"]]) + "\n")
    tm = sum(r["n_changed_methods"] for r in results.values())
    tc = sum(r["n_changed_classes"] for r in results.values())
    print(f"\nWrote {len(results)} commits -> {out_path}  | total changed methods={tm}, classes={tc}")


if __name__ == "__main__":
    main()
