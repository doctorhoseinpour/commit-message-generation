"""Faithful re-implementation of OMEGA's automated metric pipeline.

Mirrors omega/evaluation/evaluate_cm.py::evaluate_machine_generated_text:
  - lowercase + strip every char except [a-z0-9_ .]  (this also deletes newlines,
    colons, backticks, punctuation -> heavy normalization that inflates similarity)
  - BLEU  = HuggingFace `sacrebleu` corpus score (0-100)
  - ROUGE-L = HuggingFace `rouge` rougeL * 100
  - METEOR = HuggingFace `meteor` * 100
and their "valid CM" filter: keep only predictions matching r".*:[^\n]*\n?.*"
(i.e. containing a colon -> the `type: subject` header).

We keep both `normalize=True` (their setting, for the fidelity gate) and
`normalize=False` (for the metric-pipeline audit) switchable.
"""
import re
import warnings

warnings.filterwarnings("ignore")
import evaluate

_bleu = evaluate.load("sacrebleu")
_rouge = evaluate.load("rouge")
_meteor = evaluate.load("meteor")

_NORM_RE = re.compile(r"[^a-z0-9_ \.]")
# NB: their code is `.str.match(".*:[^\n]*\n?.*", re.DOTALL)` but pandas'
# 2nd positional arg is `case`, not `flags` -> re.DOTALL was NEVER applied.
# We reproduce their *actual* behavior: plain pattern, default flags.
_VALID_PAT = r".*:[^\n]*\n?.*"


def normalize(text: str) -> str:
    """Their exact normalization."""
    return _NORM_RE.sub("", str(text).lower())


def valid_cm_mask(series):
    """Their 'valid CM' filter: prediction must contain a colon on the first line
    (the `type: subject` header)."""
    return series.astype(str).str.match(_VALID_PAT, na=False)


def corpus_metrics(predictions, references, do_normalize=True):
    """Corpus-level BLEU / ROUGE-L / METEOR, matching their evaluate_generation."""
    P = [normalize(p) if do_normalize else str(p) for p in predictions]
    R = [normalize(r) if do_normalize else str(r) for r in references]
    out = {}
    try:
        out["BLEU"] = round(_bleu.compute(predictions=P, references=R)["score"], 2)
    except ZeroDivisionError:
        out["BLEU"] = 0.0
    out["ROUGE-L"] = round(_rouge.compute(predictions=P, references=R)["rougeL"] * 100, 2)
    out["METEOR"] = round(_meteor.compute(predictions=P, references=R)["meteor"] * 100, 2)
    return out


def row_metrics(pred, ref, do_normalize=True):
    """Per-commit (sentence-level via single-item corpus) metrics."""
    return corpus_metrics([pred], [ref], do_normalize=do_normalize)
