# Handoff → Next Phase: reproduce FIDEX + the LLM judge, score on the benchmark

**Written:** 2026-05-30. **Supersedes the old Stage-1 plan.** Read `01` (the critique) and `04` (the benchmark) first.

---

## 1. Where we are (one paragraph)
We audited OMEGA ("Context Conquers Parameters", ICSE'25) and **verified** its "8B SLM rivals GPT-4" headline rests
on a trivially easy benchmark (the 381 OMG/FIDEX commits: median **4** changed lines, max **30**, 91% single-file),
a circular metric (quality = similarity to GPT-4's own output), and an uncontrolled model-vs-pipeline comparison
(GPT-4 was never run inside the FIDEX pipeline) — see `01-omega-audit-findings.md`. We then built a **harder,
real-world, contamination-free benchmark** from the **AIDev** dataset and it is **done**: **366 complex Java commits**
(median churn **81 = 20×** the 381; 100% above their max; 80% multi-file; rank-biserial **+1.00** vs the 381). The
benchmark, with full diffs + messages + PR/issue context + provenance, is materialized locally at
**`data/aidev/build/curated_benchmark.jsonl`**. Recipe + rationale in `04-curation-plan.md`; dataset facts in `03`.

## 2. Key facts locked this phase (don't re-litigate)
- **The benchmark = 366 commits**, recipe `aidev_pool.curated_core()`: file-level Java, churn>30 (> OMG's max),
  Java ≥90% of churn, merged, full diff present, non-Javadoc, informative message. Tiers T1–T4 (78/138/94/56).
- **Candidate A = "the human-merged commit message that shipped with an agent PR"** — NOT verified pure-AI output.
  AIDev's `agent` label is a PR-level detection signal (branch prefix / bot account / footer), not proof of who
  wrote the message; the underlying model is never recorded. Only 11% (40/366) carry a machine-verifiable AI marker.
  Because our judge is **reference-free (scores against the diff)**, this provenance does not threaten validity —
  A is just a real-world competitor. (Full detail: `03` §6; cite AIDev papers arXiv **2602.09185** = dataset,
  **2507.15003** = framing/detection.)
- **Two angles that make the paper sharp:** (a) **contamination-free** — AIDev commits are May–Aug 2025, *after*
  GPT-4/Llama-3 training cutoffs, so unlike the old Apache 381 they can't be memorized; (b) **complexity-controlled**
  — we have the hard tail the 381 lacked.
- **Repo concentration (28 repos, top-3 ≈67%) is a named limitation, NOT a confound** — within-commit paired design
  holds repo constant; complexity spans 16–18 repos/tier; handle residual repo↔churn (η²=0.48) with a repo random
  effect + the per-repo-capped 156 robustness set. (`03` §5 / `04` §5.)

## 3. The mission for the NEXT session
Stand up the two pipelines and prove they work on our benchmark, **before** spending on the GPT-4 baseline:
1. **Reproduce FIDEX / OMEGA (the 8B pipeline).** Run it on the 366 diffs to produce **candidate B** (the SLM message).
2. **Reproduce the LLM-as-judge (Zeng et al., ICSE'26, arXiv 2507.10906).** Reference-free, score a message **against
   the git diff** on **What** + **Why**, **5-point Likert (0–4)**, **CoT + few-shot**, **temp 0.25**. (Protocol text:
   `docs/judge.txt` / the judge PDF.)
3. **Sanity pass:** judge **candidate A (original message)** and **candidate B (FIDEX)** against the diff on a small
   pilot (~20–30 commits). Confirm (i) FIDEX produces sane messages on complex diffs, (ii) the judge gives stable,
   sensible What/Why scores. **Only then** decide the GPT-4 baseline (below).
4. **Decide the GPT baseline (C).** Reminder of the logic (don't skip it): OMEGA's claim is *relative* (SLM ≈ GPT-4),
   so testing it **requires** running GPT-4 ourselves — the AIDev message is NOT a GPT baseline. The decisive,
   confound-free experiment is **GPT-4 inside the FIDEX pipeline** (swap only the model, hold the pipeline fixed),
   alongside GPT-4 in its native OMG pipeline. Generation cost is small; the judge is the main cost and is paid per
   candidate regardless. (Full reasoning lived in this session; the short version is in this list.)

## 4. The benchmark artifact (what each record gives the pipelines/judge)
`data/aidev/build/curated_benchmark.jsonl` — one self-contained JSON record per commit:
`sha`, repo + url + license + stars · **`commit_message`** (candidate A) + `commit_author/committer` + provenance
tags `has_ai_footer`, `committer_is_bot` · `agent`, `task_type`, `tier`, complexity (`churn, java_churn,
java_frac_churn, n_files, n_java_files, n_nonjava_files`) · **`pr_title` + `pr_body`** · **`linked_issues`**
(title+body) · **`changed_files`** (per-file patch) + a reconstructed **`diff`** string · `n_reviews`.
Flat summary: `curated_index.csv`. Rebuild any time: `aidev_download.py` → `aidev_build.py` (all local after download).

## 5. Blockers / things to line up (flag early)
- **FIDEX repro needs:** GPU (~8 GB, 4-bit 8B Llama-3) + vLLM; **the OMEGA figshare assets are DEAD (403)** —
  `datasets.zip`, `MMS.zip`, `java-jars.zip`, `training_data_semantic_embedding.pt` — recover from the authors/DOI
  or rebuild. Java method/class extraction uses **JavaParser** + SciTools **Understand** (`und`, needs a license).
  The benchmark stores `repo@sha` so Java method/class bodies can be cloned + extracted.
- **Judge needs:** an API key for GPT-4 (`gpt-4-0613`, the Zeng-validated judge) — or stand up an open judge
  (Qwen2.5-72B / QwQ-32B, also validated, cheaper). Judge ≈ $0.08/example.
- **Judge design is still OPEN (pending peer review):** principle = **one consistent blinded judge/panel scores all
  candidates per commit; never route the judge by candidate.** Two costed options in `03` §7.

## 6. What to read (minimal — don't drag the whole journey)
`04-curation-plan.md` (the benchmark/recipe) · `01-omega-audit-findings.md` (the critique) · `03` §6 (provenance,
for citation) + §7 (judge protocol) · the judge PDF + `docs/judge.txt` · `docs/fidix.pdf` (FIDEX) as needed ·
memory `aidev-dataset`. The AIDev scripts are `analysis/aidev_*.py`; the OMEGA-audit scripts (`analysis/difficulty.py`,
`distributions.py`, `stratified.py`, `hardest.py`, `verify_diffs.py`, `fidelity_check.py`, `metrics.py`) are
**Stage-0 evidence for `01`** — kept for reproducibility, not needed to move forward.

## 7. Repo map (post-cleanup)
- `data/aidev/raw/` — local AIDev parquet (gitignored). `data/aidev/build/` — **the benchmark** (jsonl + index).
- `analysis/aidev_{download,load,difficulty,pool,overlay,build}.py` — the dataset pipeline.
- `docs/findings/` — `01` (audit) · `02` (this handoff) · `03` (AIDev analysis) · `04` (recipe) · `figures/` · `README`.
- `docs/` — papers: `fidix.pdf` (OMEGA), `omg.pdf` (OMG), the judge PDF + `.txt` extracts.
- `omega/` — cloned OMEGA repo + released CSVs (`cmg_results/.../FIDEX.csv` = the 381 baseline).
