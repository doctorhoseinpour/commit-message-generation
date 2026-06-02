#!/usr/bin/env python3
"""
Export a small blinded bundle for the Claude cross-check (user's subscription).

Renders the EXACT cmeval few-shot+CoT unified judge prompt (imported verbatim from the package)
for ~5 pilot commits x both candidates, with candidate identities hidden behind a randomized
"Message 1/2" label. The user pastes each block into a Claude session; Claude returns the same
{Reason, What, Why} JSON the automated judge produces, giving an independent agreement read.

A key file (NOT to be shown to the rater) records which blinded label maps to A vs B.
"""
import argparse
import json
import random
from pathlib import Path

from cmeval.llm_metrics.prompts.unified_prompts import (
    UNIFIED_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_COT as TMPL,
)

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/aidev/build/curated_benchmark.jsonl"
FIDEX_OUT = ROOT / "analysis/fidex/out/candidate_B.jsonl"
OUT_DIR = Path(__file__).resolve().parent / "out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5, help="number of commits to export")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    cands = [json.loads(l) for l in open(FIDEX_OUT)]
    diff_by_sha = {json.loads(l)["sha"]: json.loads(l)["diff"] for l in open(BENCH)}

    rng.shuffle(cands)
    sel = cands[: args.k]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = ["# Claude cross-check bundle (blinded)\n",
              "For each commit below, two prompts are given (Message 1 and Message 2). Paste each",
              "into Claude and record the returned JSON `{Reason, What, Why}`.\n"]
    key = []
    for c in sel:
        diff = diff_by_sha[c["sha"]]
        msgs = [("A", c["candidate_A"]), ("B", c["candidate_B"])]
        rng.shuffle(msgs)
        bundle.append(f"\n---\n## Commit {c['sha'][:8]} ({c.get('repo_full_name')}, {c.get('tier')})\n")
        for i, (src, msg) in enumerate(msgs, 1):
            key.append({"sha": c["sha"], "label": f"Message {i}", "source": src})
            bundle.append(f"\n### Message {i}\n\n````\n{TMPL.format(diff=diff, message=msg)}\n````\n")

    (OUT_DIR / "claude_crosscheck.md").write_text("\n".join(bundle))
    (OUT_DIR / "claude_crosscheck_key.json").write_text(json.dumps(key, indent=2))
    print(f"Wrote {OUT_DIR/'claude_crosscheck.md'} ({len(sel)} commits) and the blinding key.")


if __name__ == "__main__":
    main()
