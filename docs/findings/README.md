# Findings & Handoffs

Durable record of what we've established and where we're going. **Start with `08` (the current handoff).**

## Contents
- **[08-handoff.md](08-handoff.md)** — **START HERE.** Current resume point: the 3-RQ study, locked decisions
  (16K window, bundled truncation, the 3 SLMs), what's built on disk, the **measured** summary-cost +
  prompt-length numbers, and the ordered next steps.
- **[09-judge-canon.md](09-judge-canon.md)** — the **canonical judge**: MODEL-DRIVEN penalty scoring (0–4)
  on the 4 FIDEX criteria (`run_judge_penalty.py`), why it replaced the saturating cmeval 0–4 judge, and the
  pilot B-vs-C result (**C beats B decisively**: Δ +1.10 Claude / +1.17 gpt-4o, both p<0.0001).
- **[07-cost-and-budgeting.md](07-cost-and-budgeting.md)** — RQ2/RQ3 backbone: the per-method call-cost model
  (MMS=10 / CMMS=6) + §6 the **measured** 366-commit costs and 16K prompt-length/truncation results.
- **[05-repro-fidelity.md](05-repro-fidelity.md)** — deviation ledger: every departure from the published
  OMEGA/OMG pipelines + the Zeng judge, with reason + recovery path, and the gates that bound them.
- **[01-omega-audit-findings.md](01-omega-audit-findings.md)** — the audit of OMEGA/OMG (ICSE'25): the verified
  findings (easy benchmark, circular metric, provenance, model-vs-pipeline confound). The critique we build on.
- **[03-aidev-analysis.md](03-aidev-analysis.md)** — AIDev: schema/links/license/load, the harder-than-381
  evidence, message **provenance** (§6), the judge protocol (§7), and the curation recipe → **366 commits**
  (single source of truth: `analysis/aidev_pool.curated_core()`).
- **[figures/](figures/)** — `aidev_vs_381.png` + the audit figures.

## TL;DR
We verified OMEGA's "8B beats GPT-4" rests on a trivially easy benchmark (the 381: median 4 changed lines),
a circular metric, and an uncontrolled model-vs-pipeline comparison; then built a harder one — **366 real,
complex, contamination-free Java commits** from **AIDev** (`data/aidev/build/curated_benchmark.jsonl`). The
study is now a 3-RQ paper (capability-under-complexity, cost/sustainability, context-budgeting). The B
(SLM-OMEGA) and C (GPT-4-OMG) candidates are **generated** (`analysis/fidex/generate.py`) and the 24-commit
pilot is **judged** with the canonical **model-driven penalty judge** (`09`): **C (OMG) beats B (OMEGA)
decisively** — Δ +1.10 (neutral Claude) / +1.17 (gpt-4o), both p<0.0001, agreeing across judge families.
Next: scale generation + judging to the full 366. See `08` then `09`.
