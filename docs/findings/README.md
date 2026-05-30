# Findings & Handoffs

Durable record of what we've established and where we're going. **Start with `02` (the handoff).**

## Contents
- **[02-next-session-handoff.md](02-next-session-handoff.md)** — **START HERE.** Where we are + the next phase:
  reproduce FIDEX (8B) and the LLM-as-judge, score on the benchmark, then decide the GPT-4 baseline. Blockers + repo map.
- **[01-omega-audit-findings.md](01-omega-audit-findings.md)** — the audit of OMEGA/OMG (ICSE'25): the 5 verified
  findings (easy benchmark, circular metric, provenance, model-vs-pipeline confound) + verdict. The critique we build on.
- **[03-aidev-analysis.md](03-aidev-analysis.md)** — AIDev: schema/links/license/load recipe, language distribution,
  the harder-than-381 evidence, message **provenance** (§6, for citation), and the judge protocol (§7).
- **[04-curation-plan.md](04-curation-plan.md)** — the locked recipe (file-level Java, `churn>30`, Java≥90% of churn,
  merged, non-Javadoc, informative msg → **366 commits**), tiers, sub-cohorts, the per-item record.
- **[figures/](figures/)** — `aidev_vs_381.png` (benchmark vs the 381) + the audit figures `h1`/`h2`/`h3`.

## TL;DR
We **verified** OMEGA's "8B beats GPT-4" headline rests on a trivially easy benchmark (the 381: median 4 changed
lines, max 30, 91% single-file), a circular metric (quality = similarity to GPT-4's own output), and an uncontrolled
model-vs-pipeline comparison (GPT-4 never run inside the FIDEX pipeline). We then **built the harder benchmark**:
**366 real, complex, contamination-free Java commits** from **AIDev** (median churn 81, 100% above the 381's max,
rank-biserial +1.00), materialized at `data/aidev/build/curated_benchmark.jsonl`. **Next:** reproduce FIDEX + the
LLM judge, score messages against the diff, then run the GPT-4 baseline to test the claim head-to-head. Code in
`../../analysis/aidev_*.py`.
