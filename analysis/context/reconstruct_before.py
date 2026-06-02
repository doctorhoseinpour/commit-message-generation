#!/usr/bin/env python3
"""Build full before/after method+class bodies for ALL 366 commits WITHOUT a GH token and
WITHOUT cloning -- by reconstructing each before-file via reverse-applying the per-file diff
to the after-file (both already on hand: after via tokenless raw.githubusercontent + cached;
patch from the benchmark record). Proven 95%+ byte-exact vs true parent files on the pilot.

Output mirrors build_code_context.py full mode: {sha, repo, methods:[{file,name,before_body,
after_body}], classes:[...]} -> analysis/context/out/code_context_366_full.jsonl
"""
import json, subprocess, tempfile, os, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(__file__))
import build_code_context as B   # reuse fetch_file, parse_units, changed_lines, _hit

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/aidev/build/curated_benchmark.jsonl"
OUT   = ROOT / "analysis/context/out/code_context_366_full.jsonl"

def reverse_file(after_text, patch):
    """before = reverse-apply(patch) to after_text. Returns (text|None, ok)."""
    with tempfile.TemporaryDirectory() as td:
        open(os.path.join(td, "f.java"), "w").write(after_text)
        full = "--- f.java\n+++ f.java\n" + patch + ("" if patch.endswith("\n") else "\n")
        open(os.path.join(td, "p.diff"), "w").write(full)
        r = subprocess.run(["git", "apply", "-R", "-p0", "--recount", "p.diff"],
                           cwd=td, capture_output=True, text=True)
        if r.returncode != 0:
            return None, False
        return open(os.path.join(td, "f.java")).read(), True

def before_from_removed(patch):
    """A 'removed' file: reconstruct its content from the deletion-only patch (the '-' lines)."""
    out = []
    for ln in patch.splitlines():
        if ln.startswith("@@") or ln.startswith("+++") or ln.startswith("---"):
            continue
        if ln.startswith("-"):
            out.append(ln[1:])
        elif ln.startswith("+"):
            continue
        else:
            out.append(ln[1:] if ln[:1] == " " else ln)
    return "\n".join(out)

def process(rec):
    repo, sha = rec["repo_full_name"], rec["sha"]
    methods, classes = [], []
    n_files_fail = 0
    n_java = 0
    for f in rec["changed_files"]:
        path = f["filename"]
        if not path.endswith(".java"):
            continue
        n_java += 1
        status, patch = f.get("status"), f.get("patch") or ""
        after = B.fetch_file(repo, sha, path) if status != "removed" else None
        # reconstruct before
        if status == "added":
            before = None
        elif status == "removed":
            before = before_from_removed(patch) if patch else None
        else:  # modified / renamed
            if after is not None and patch:
                before, ok = reverse_file(after, patch)
                if not ok:
                    n_files_fail += 1
            else:
                before = None
        a_m, a_c = B.parse_units(after)
        b_m, b_c = B.parse_units(before)
        added, removed = B.changed_lines(patch)
        a_by, b_by, seen = {m["name"]: m for m in a_m}, {m["name"]: m for m in b_m}, set()
        for m in a_m:
            if B._hit(m, added):
                bm = b_by.get(m["name"])
                methods.append({"file": path, "name": m["name"],
                                "before_body": bm["text"] if bm else None, "after_body": m["text"]})
                seen.add(m["name"])
        for m in b_m:
            if m["name"] in seen or not B._hit(m, removed):
                continue
            am = a_by.get(m["name"])
            methods.append({"file": path, "name": m["name"],
                            "before_body": m["text"], "after_body": am["text"] if am else None})
            seen.add(m["name"])
        cls = {}
        for c in a_c:
            if B._hit(c, added):
                cls[c["name"]] = {"file": path, "name": c["name"], "body": c["text"]}
        for c in b_c:
            if B._hit(c, removed) and c["name"] not in cls:
                cls[c["name"]] = {"file": path, "name": c["name"], "body": c["text"]}
        classes.extend(cls.values())
    return ({"sha": sha, "repo": repo, "n_java_files": n_java,
             "n_changed_methods": len(methods), "n_changed_classes": len(classes),
             "methods": methods, "classes": classes}, n_files_fail)

def main():
    bench = [json.loads(l) for l in open(BENCH)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tot_fail = mod = add = dele = 0
    with open(OUT, "w") as out:
        for i, rec in enumerate(bench, 1):
            r, nf = process(rec)
            tot_fail += nf
            for m in r["methods"]:
                b, a = m["before_body"], m["after_body"]
                if b and a: mod += 1
                elif a: add += 1
                else: dele += 1
            out.write(json.dumps(r) + "\n")
            if i % 50 == 0:
                print(f"[{i}/{len(bench)}] running... modified={mod} added={add} deleted={dele} file_fails={tot_fail}")
    print(f"\nDONE {len(bench)} commits -> {OUT}")
    print(f"methods: modified(before+after)={mod}  added={add}  deleted={dele}  total={mod+add+dele}")
    print(f"reverse-apply file failures (before missing for those files): {tot_fail}")

if __name__ == "__main__":
    main()
