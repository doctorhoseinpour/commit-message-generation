# Curation Recipe — the "harder-than-OMG" Java commit benchmark

**Date:** 2026-05-30 · Companion to `03-aidev-analysis.md`. Defines the exact filter that turns AIDev's
curated subset into a benchmark **verifiably more complex** than the 381 OMG/FIDEX commits, plus the per-item
record Stage 2 must build. **This is the plan; Stage 2 executes it.** Numbers are from `analysis/aidev_pool.py`
(`curated_core()` is the single source of truth for the recipe) and `aidev_overlay.py`.

---

## 1. Goal & constraints
- **Unit = a commit** (matches the 381 baseline). **Candidate A = `pr_commits.message`** — but see provenance
  (`03` §6): for ~89% of the core (Codex/Cursor) this is committed under the human account with no AI marker, so
  candidate A = *"the human-merged message that shipped with an agent-driven PR"* (human-in-the-loop), not provably
  pure model output. The underlying model is never recorded. Tag each item with `has_ai_footer` + `committer_is_bot`.
- **Java**, because the FIDEX/OMG pipeline is Java-only (JavaParser + SciTools Understand + per-method/class extraction).
  → keep C/other languages OUT (they can't run through B and C; see §7).
- **Verifiably harder than the 381** (median churn 4, max 30, 91% single-file): every kept commit clears that envelope.
- **Real code, reviewed, recoverable**: no Javadoc-only changes, no junk messages, merged, diff in hand.
- **Budget-aware**: ~300–400 keeps Stage-4 judging affordable (~$0.08/example × 3 sources × judge(s)).

## 2. The locked recipe
Apply to the per-commit table `out/difficulty_aidev.csv` (code: `aidev_pool.curated_core()`):

```
keep a commit iff:
  touches_java        == 1          # changes >=1 .java file
  churn > 30                        # more lines changed than OMG's LARGEST commit (their max was 30)
  java_frac_churn     >= 0.90       # Java is >=90% of the changed lines ("Java-dominant")
  merged              == True       # human-reviewed & accepted
  patch_present_frac  == 1.0        # full diff already in the dataset (usable as-is)
  task_type           != "docs"     # drop Javadoc / comment-only changes
  informative message               # drop sign-off-only / "merge" / "bump" / empty (is_junk_msg)
```
→ **366 commits, 28 repos.** Median churn **81** (20× the 381 median of 4), **100% above the 381 max**,
**80% multi-file** (vs 9% in 381), **median Java share 100%**. Mann-Whitney vs the 381 (churn):
rank-biserial **+1.00**, p≈2.8e-124 — near-complete separation (see `figures/aidev_vs_381.png`).
Task mix: feat 133, test 117, fix 68, refactor 40, chore 6, perf 2. Agents: Codex 298, Copilot 51, Cursor 8,
Claude 6, Devin 3.

### Why `java_frac_churn >= 0.90` and not 100% (Java-only)
Strict 100%-Java is only ~184–192 clean commits and is *more* repo-skewed (one hospital app = 42%). Loosening to
"≥90% of changed lines are Java" lands at 366 and improves diversity (top repo 42%→29%). **The ≤10% non-Java
tagalong is benign:** 187 of the 366 are still 100% Java; the other 179 carry a tiny median of ~2–3 non-Java lines,
almost all **`.md` docs/changelogs, `.xml`/`.json`/`.properties` config, and a few `.xhtml`/build files** — exactly
the "real commit also touches a README/config" content that OMG's *whole-commit Java-only* filter discarded (which
is *why* their benchmark collapsed to 4-line commits). FIDEX still has ≥90% Java to parse; the rest is context.

## 3. Complexity tiers (for stratified sampling & subgroup analysis)
From the 366-commit cohort:

| tier | churn | N | character |
|---|---|--:|---|
| T1 moderate | 31–50 | 78 | small multi-file edits, still > 381 max |
| T2 substantial | 50–100 | 138 | real features/fixes |
| T3 large | 100–200 | 94 | sizeable changes |
| T4 very large | 200+ | 56 | big refactors / sweeping changes |

(Counts: ≥30→366, ≥50→288, ≥100→150, ≥200→56.) Sample proportionally (or with a per-tier floor) so the benchmark
keeps the **hard tail** the 381 lacked, and Stage 4 can test "does parity fade with difficulty?" over real range.

## 4. Sub-cohorts to TAG (flags on the same 366 items, not separate benchmarks)
- **Strict Java-only** (`n_nonjava_files == 0`): **187 of 366** — the 381-comparable subset; lets Stage 3/4 control
  for "is any gap caused by the aux files?"
- **Repo-primary-Java** (`repo_lang == "Java"`): **252 of 366** — the "real Java project" (Apache-OMG-like) subset.
- **Has linked issue** (~16%) and **has message body** (~17%): richest "Why" context for the judge's Why dimension.

## 5. Repo concentration — a named limitation, NOT a confound
The RQ is about the **complexity axis** (does SLM/OLLM-vs-proprietary parity hold as changes get more complex?),
not repo-representativeness — so curation optimizes for complexity, not repo balance. The 366 are concentrated
(28 repos; top `jdereg/java-util` ≈29%, top-3 ≈67%; the 381 is more even at top ≈11% only because it sampled 381
from 35,431 *trivial* commits). This does not threaten the RQ, for three reasons, verified in `03` §5:
1. **Within-commit paired design** — the three messages per commit are judged on the same diff, so repo cancels.
2. **Complexity isn't owned by the big repos** — every churn tier spans 16–18 repos and the *hardest* tier is the
   *most* diverse (58% long-tail; `jdereg` drops 37%→9% from T1→T4). The complexity effect can't be a single-repo effect.
3. **Residual repo↔churn correlation (η²=0.48) is controlled at analysis time** — Stage 4 fits the complexity trend
   with **repo as a random effect** and re-confirms it on the **per-repo-capped 156** (≤15/repo, no repo >~10%).

(Neither the OMG nor the OMEGA paper reports its repo distribution at all — one sentence each, no per-project counts,
strata undefined. We reconstructed the 381's spread from their released CSV. So disclosing ours + the cap is strictly
*more* transparent than the baseline, not less.)

## 6. Per-item record Stage 2 must materialize
For each kept commit (one JSON/row):
- `sha`, `repo_full_name`, `repo_url`, `pr_id`, `pr_number`, `html_url`, `repo_license`, `repo_stars`
- **diff:** assembled from `pr_commit_details` patches for the sha (per-file; all present by the recipe). Store raw
  per-file patches + a reconstructed unified diff (synthetic `diff --git` headers).
- **candidate A:** `pr_commits.message` + `agent` label + provenance tags `has_ai_footer`, `committer_is_bot`,
  `author`/`committer` (so the provably-AI subset can be analyzed separately; see `03` §6).
- **context for pipelines / judge "Why":** PR `title`+`body`; linked `issue.title`+`body` if present.
- **complexity fields:** `n_files, n_java_files, n_nonjava_files, churn, java_churn, java_frac_churn, tier`.
- **provenance/quality:** `merged`, `task_type`, sub-cohort flags (§4).
- **for FIDEX (Stage 3):** list of changed `.java` files + clonable `repo@sha` so method/class bodies can be extracted.

## 7. Scope decisions made during curation analysis
- **C / other languages: OUT.** A C-only cohort exists (~36 clean commits) but C **cannot run through FIDEX/OMG**
  (Java-only tooling), so it would break the 3-way comparison for those items. Not worth it; Java-only benchmark.
- **`docs` task-type (Javadoc-only): OUT** — weak test of message generation (describing comment additions).
- **`multi-file`: NOT required** — a single large `.java` change (churn>30) is already harder than any 381 commit;
  requiring multi-file needlessly halved the pool. (The cohort is 80% multi-file anyway.)

## 8. Budget & target size
- **Target met: 366** (within the 300–400 goal). Keep all 366, or stratified-sample across T1–T4; report the
  per-repo-capped 156 as a robustness check.
- Judge cost at N≈366 (Zeng protocol, ~$0.08/ex × 3 sources): **panel ≈ $180** / **budget-single+audit ≈ $115**
  (judge design **pending peer review** — see `03` §6). **Pilot ~150 first.**

## 9. Open decisions before Stage 2 executes
1. **Java purity:** locked at **≥90%** (this doc). Confirm, or move to ≥95% (→326) for a stricter cut.
2. **Diversity:** run headline on 366 and report capped-156 as robustness — or make 156 the primary? (Recommend: 366 primary.)
3. **`test` task-type** (117 of 366): keep (legit complex Java test code) or down-weight? (Recommend: keep, tag it.)
4. **Judge design:** finalize (a) panel vs (b) budget+audit after peer consultation.

## 10. Reproduce / build  (DONE — the benchmark is materialized locally)
```
cd analysis
../.venv/bin/python aidev_download.py     # ONE-TIME online: curated parquet -> data/aidev/raw/ (~600 MB, gitignored)
../.venv/bin/python aidev_difficulty.py   # per-commit complexity+provenance table
../.venv/bin/python aidev_pool.py         # LOCKED RECIPE summary (N=366) + funnel + tiers
../.venv/bin/python aidev_overlay.py      # out/aidev_vs_381.png + how-much-harder table vs the 381
../.venv/bin/python aidev_build.py        # -> data/aidev/build/curated_benchmark.jsonl (full diff+msg+PR+issue+provenance)
```
`curated_core()` in `aidev_pool.py` is the single source of truth for §2. Shipped artifact =
`data/aidev/build/curated_benchmark.jsonl` (one self-contained record per commit) + `curated_index.csv`.
All processing is local after the one-time download; nothing re-queries HuggingFace.
